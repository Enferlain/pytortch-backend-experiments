# matmul-conv-templates Specification

## Purpose

Enables Inductor matmul and native NHWC convolution templates backed by `cubek-matmul`,
`cubek-convolution`, and `cubek-compose`, with fused descriptor epilogues, general resource-aware
candidate selection, deferred downstream-fusion-aware realization selection, and reproducible CUDA
toolchain header resolution.

## ADDED Requirements

### Requirement: Reproducible version-compatible CUDA header toolchain

Compiling tiled contraction kernels through the CUDA C++ / NVRTC backend SHALL resolve CUDA core,
CCCL (`include/cccl`), and CRT (`include/crt/mma.h`) headers from a reproducible, version-matched
CUDA toolkit configuration matching PyTorch's CUDA major.minor version. Missing or version-mismatched
headers SHALL fail explicitly with an actionable diagnostic naming the missing header root or
version mismatch rather than falling back to mismatched host headers or opaque NVRTC parse errors.

#### Scenario: Isolated environment resolves version-matched CUDA 13.0 headers

- **WHEN** the isolated `.venv` environment is configured using the repository toolchain setup and a staged matmul or convolution template is compiled
- **THEN** NVRTC receives the CUDA core, CCCL, and CRT include directories matching PyTorch's CUDA 13.0 version, and compilation succeeds without referencing external mismatched host toolkits

#### Scenario: Missing CCCL or CRT headers fail with clear diagnostic

- **WHEN** the configured CUDA header root lacks `include/cccl` or `include/crt/mma.h` (or reports a mismatched CUDA major.minor version)
- **THEN** toolkit verification reports an explicit actionable error naming the missing directory or version mismatch before invoking NVRTC

### Requirement: General resource-aware occupancy and candidate ranking

Analytical candidate selection SHALL use an architecture-neutral resource and occupancy model
derived from device hardware properties (register limits, warp register allocation granularity,
shared memory, resident block/warp limits, and SM count). The model SHALL separate physical
legality from estimated register spilling, occupancy, and wave utilization without hardcoding
architecture-specific constants.

#### Scenario: Register-file spilling candidate is demoted without marking it illegal

- **WHEN** a candidate satisfies per-thread register limits and shared-memory capacity (legally executable) but its per-block register footprint (accounting for warp register allocation granularity) forces register spills or single-wave under-occupancy on the target SM
- **THEN** the candidate remains physically legal while its analytical cost reflects the spilling and occupancy penalty, preventing it from outranking well-fitting candidates

#### Scenario: Wave-quantized skinny contraction prefers higher SM utilization

- **WHEN** a skinny contraction (such as weight-gradient `dW` with small `M` and large `K`) has candidates whose tile grid under-fills available SMs alongside candidates that expose more cubes or split along `K`
- **THEN** the occupancy and wave-utilization model accounts for `ceil(cubes / (sm_count * resident_cubes_per_sm))` and ranks higher-utilization candidates ahead of severely under-occupied configurations

#### Scenario: Analytical shortlist quality qualified against exhaustive dataset and held-out shapes

- **WHEN** the analytical selector is evaluated on the preserved exhaustive 59-candidate dataset and held-out scoreboard geometries
- **THEN** top-1 regret, top-K recall, shortlist regret, and CPU selection overhead are measured and verified to preserve competitive candidates within the configured shortlist budget

### Requirement: Matmul templates with fused epilogues and exact rounding boundaries

The backend SHALL support matmul template lowering for `mm`, `addmm`, `bmm`, and `baddbmm` across
FP16, BF16, FP32 IEEE, and FP32 TF32 policies and contiguous, transposed, batched, and broadcast
layouts, with vertical fusion of pointwise epilogues. Fused epilogues SHALL receive the accumulator
dtype and enforce Inductor's `store_output` rounding boundary (`addmm`/`baddbmm` in accumulator
precision, then `acc -> output_dtype -> acc` before downstream ops), honoring
`emulate_precision_casts`.

#### Scenario: Fused cast-to-FP32 residual preserves BF16 matmul output boundary

- **WHEN** `(a @ b).to(torch.float32) + residual_fp32` with BF16 inputs `a`, `b` is compiled with `emulate_precision_casts=False` and fused into a single matmul template kernel
- **THEN** the matmul result is rounded to BF16 before widening to FP32 and adding `residual_fp32`, matching eager PyTorch and Inductor+Triton within FP32 ULP tolerance rather than leaking unrounded FP32 accumulator precision

#### Scenario: Fused bias-activation-residual matches precision and emulates barriers when requested

- **WHEN** `F.silu(torch.addmm(bias, a, b)) + residual` in BF16 or FP16 is compiled under both `emulate_precision_casts=False` and `emulate_precision_casts=True`
- **THEN** `addmm` bias addition runs in FP32 accumulator precision, the post-`addmm` output boundary rounds to storage dtype, downstream pointwise ops stay in FP32 when `emulate_precision_casts=False` and materialize low-precision barriers when `emulate_precision_casts=True`, and outputs match eager and Inductor+Triton

#### Scenario: Matched FP32 IEEE and TF32 precision policies

- **WHEN** FP32 matmul templates are compiled under IEEE precision versus TF32 precision
- **THEN** IEEE mode never enables lossy TF32 rounding and matches FP64 reference within IEEE FP32 error bounds, while TF32 mode engages TF32 tensor-core execution matching cuBLAS and Inductor+Triton TF32 accuracy

#### Scenario: Operation-specific zero-extent semantics are preserved

- **WHEN** a matmul template (static or dynamic) is executed with a zero extent:
  - `M == 0`, `N == 0`, or `B == 0`
  - `K == 0` with `M > 0, N > 0, B > 0` for `mm` or `bmm` (with or without fused epilogue)
  - `K == 0` with `M > 0, N > 0, B > 0` for `addmm` or `baddbmm` with arbitrary `alpha`, `beta` (including `beta == 0` with NaN/Inf in `self`), and fused epilogue
- **THEN** empty-output shapes execute as zero-launch no-ops without invoking CubeK; `K == 0` on `mm`/`bmm` produces exact zeros fed through any fused epilogue; and `K == 0` on `addmm`/`baddbmm` produces `beta * self` (respecting PyTorch's `beta == 0` short-circuit semantics) fed through any fused epilogue

### Requirement: Deferred downstream-fusion-aware realization selection

Template selection SHALL defer until Inductor's scheduler observes downstream fusion partners
rather than committing during lowering. Default mode (`max_autotune=False`) SHALL choose between
ordinary vendor execution (`inductor_extern`) and CubeK templates using observed fusion context;
`max_autotune` SHALL benchmark fused CubeK templates against vendor execution plus a compiled
CubeCL epilogue. Ordinary vendor execution SHALL remain distinct from fallback.

#### Scenario: Unfused standalone GEMM in default mode selects ordinary vendor library

- **WHEN** a standalone large BF16 matmul with no fusible downstream epilogue is compiled in default mode (`max_autotune=False`)
- **THEN** deferred selection resolves it to ordinary cuBLAS execution (`inductor_extern`) without compiling CubeK matmul kernels and without recording an unsupported-capability fallback

#### Scenario: Matmul with fusible epilogue in default mode resolves to fused CubeK template

- **WHEN** a matmul followed by a fusible pointwise epilogue (or a tiny-M `FewRows` projection where CubeK outperforms cuBLAS) is compiled in default mode (`max_autotune=False`) and meets cost/legality admission
- **THEN** deferred selection resolves it to a single fused CubeK template kernel after observing the downstream consumer in the scheduler

#### Scenario: Competitive max-autotune compares fused template against vendor GEMM plus compiled CubeCL epilogue

- **WHEN** a matmul with downstream pointwise consumers is compiled with `max_autotune=True` (or `max_autotune_gemm=True`)
- **THEN** autotuning compares the fused CubeK template against vendor GEMM followed by the compiled CubeCL epilogue kernel and selects the faster valid realization

### Requirement: Native NHWC convolution templates with generic destinations and cost-gated conversions

The backend SHALL support tiled Conv2d templates for forward, `dX`, and `dW` in native `NHWC`
layout with generic fused epilogue destinations and vectorized per-channel bias. For `NCHW` inputs,
layout conversion SHALL be cost-gated and optional; ordinary cuDNN execution (`inductor_extern`)
SHALL remain the valid realization whenever native `NHWC` or conversion is not advantageous or
unsupported (including FP32 IEEE conv on Ampere).

#### Scenario: Native NHWC forward, dX, and dW convolutions execute with vectorized bias and fused epilogues

- **WHEN** native NHWC Conv2d forward (with or without bias and fused activation/residual), backward `dX`, and backward `dW` workloads in BF16, FP16, or FP32 TF32 are compiled as CubeK templates
- **THEN** per-channel bias preserves vectorized output width, fused epilogues execute in a single kernel via generic destinations, and numerical outputs match cuDNN and FP64 references

#### Scenario: General NCHW and FP32 IEEE convolutions retain cuDNN as valid vendor realization

- **WHEN** an NCHW convolution whose layout-conversion cost outweighs fusion benefit, or an FP32 IEEE convolution on Ampere, is compiled
- **THEN** the backend selects ordinary cuDNN execution (`inductor_extern`) cleanly without requiring general NCHW performance parity and without raising unsupported-capability fallback

### Requirement: Dual-GPU qualification against vendor plus compiled CubeCL epilogue and Inductor+Triton

Matmul and convolution templates SHALL be qualified on both RTX 3080 and RTX 3090 across
representative scoreboard forward, `dX`, and `dW` geometries and fused epilogue workloads.
Performance and numerical comparisons SHALL include both (a) vendor GEMM/convolution followed by a
compiled CubeCL epilogue and (b) Inductor+Triton templates at matched precision policies (IEEE,
TF32, FP16, BF16), preserving executable harnesses, raw timing rounds, and provenance.

#### Scenario: Fused template qualification reports matched competing baselines

- **WHEN** the dual-GPU qualification suite runs on RTX 3080 and RTX 3090
- **THEN** every fused matmul and native NHWC convolution workload reports intrinsic GPU duration, end-to-end latency, peak/workspace allocation, cold compile time, and numerical accuracy against both vendor-plus-compiled-CubeCL-epilogue and Inductor+Triton baselines
