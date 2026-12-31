# Design: Matmul and Convolution Templates with Fused Epilogues

## Context

See [proposal.md](file:///home/imi/Projects/pytortch-backend-experiments/openspec/changes/matmul-conv-templates/proposal.md) for motivation and scope, and [README.md](file:///home/imi/Projects/pytortch-backend-experiments/cubecl_torch/testing/results/research/matmul-conv-probe/README.md) for the empirical findings on the upgraded CubeCL `56c1012c` / CubeK `89e86be8` (`cubek-compose`) stack.

Key architectural constraints observed from the codebase and empirical probe:
1. All four canonical `cubek-compose` scope kernels (`unit`, `plane`, `cube`, `hypercube`) share one macro-generated `prepare_unchecked` / `launch_prepared_unchecked` ABI parameterized on `<EA, EL, ER, E, VO, O: Destination, I: TileOperand>`, whereas upstream `PreparedLaunch::execute*` is structural-only (20–35 µs host overhead vs 10–15 µs compiled `PreparedKernel`).
2. PyTorch's bundled `.venv/python-deps/nvidia/cu13/include` omits `include/cccl` and `include/crt/mma.h`, which NVRTC requires when `cubecl-cpp` compiles `CubeStaged` kernels (`<cooperative_groups/memcpy_async.h>`, `<cuda/barrier>`, `<mma.h>`).
3. `HardwareProperties` currently lacks per-SM/per-block register file limits, register allocation granularity, per-SM shared memory, and max resident blocks/warps per SM; upstream `TimePredictor` consequently ranked a spilling `planes=4x4` candidate (`512 × 160 = 81,920 > 65,536` regs/block) #1 (`14.5×` regression) and ignored SM wave quantization (`29.6×` regression on skinny `dW`).
4. In pinned PyTorch 2.14.1, `V.choices._finalize_template_configs` runs unconditionally for `mm`/`addmm`/`bmm`/`baddbmm`, while `kernel/conv.py` bypasses `get_template_configs`. `TritonTemplateKernel.store_output` (`select_algorithm.py:1683`) unconditionally enforces `acc -> output_dtype -> acc` after `addmm` bias and before fused epilogues even when `emulate_precision_casts=False`. `scheduler.py:5698` imports `from triton.compiler.errors import CompilationError` inside `speedup_by_fusion` (which fails in Triton-free `.venv`).

## Goals / Non-Goals

**Goals:**
- Deliver a clean three-checkpoint implementation: (1) ecosystem foundation (`CUDA 13.0` headers, resource-aware occupancy/ranking model, shared `CompiledComposeLaunch`), (2) matmul templates with fused epilogues and deferred selection, (3) native NHWC Conv2d templates with generic destinations and dual-GPU qualification.
- Generalize compiled `PreparedKernel` execution once inside `cubek-compose` / `cubecl-tile` so reduce, matmul, fused sinks, and convolutions share one warm fast path without per-algorithm duplication.
- Keep `ExternKernelOut` (cuBLAS/cuDNN) as a first-class valid realization (`inductor_extern`), never conflated with unsupported-capability fallback, and qualify fused CubeK templates directly against **vendor GEMM/conv + compiled CubeCL epilogue** as well as Inductor+Triton.

**Non-Goals:**
- Native `ops.dot`, quantized/block-scaled formats, prologue fusion, `mm_plus_mm` dual-contraction templates, manual Ampere `mma.sync`+`ldmatrix` microkernel tuning, and general NCHW convolution performance parity against cuDNN (all explicitly deferred; see `proposal.md`).

## Decisions

### Decision 1: Reproducible CUDA 13.0 header resolution via version-matched packages and `toolkit.py`

- **Choice:** Install/pin exact CUDA 13.0 header packages (`nvidia-cuda-cccl` / `nvidia-cuda-nvcc` matching PyTorch's CUDA `13.0` major.minor) in `.venv` via `scripts/isolate_python.py` (with an explicit helper/check), and update `cubecl_torch/runtime/toolkit.py` + `runtime/bridge/ffi.py` to assemble/locate a verified include root containing `include/`, `include/cccl/`, and `include/crt/mma.h` (validating version compatibility via `cuda.h` / `CUDA_VERSION` `13000` before setting `CUDA_PATH`).
- **Why:** Reproducible, self-contained, zero dependency on Windows `/mnt/c` host CUDA 13.1 installations, and zero risk of silent ABI/header mismatch with PyTorch's bundled `libnvrtc.so.13`.
- **Alternatives considered:**
  - *Symlinking Windows CUDA 13.1 headers from `/mnt/c`:* Rejected — non-reproducible, version-mismatched (13.1 vs 13.0), and slow over WSL 9P.
  - *Switching `cubecl-cuda` from `cuda-cpp` (NVRTC) to `cubecl-llvm` (NVPTX):* Rejected for `4x9.14` — changes the entire compilation pipeline and manifest baseline for all existing kernels.
  - *Rewriting `cubecl-cpp` `cp.async`/barrier/WMMA emission to raw inline PTX:* Viable long-term upstream optimization (would also slash cold NVRTC compile time from ~1.5s to ~100ms), but high-risk for a single milestone; track as a separate follow-up bead if cold compile time becomes a bottleneck.

### Decision 2: Architecture-neutral SM resource & occupancy model in `HardwareProperties` + `cubek-compose`

- **Choice:**
  1. Extend `HardwareProperties` (`sources/cubecl/crates/cubecl-ir/src/properties.rs`) with optional, architecture-neutral occupancy fields (`Option<u32>` / `Option<usize>`, defaulting to `None` on backends that don't report them):
     - `max_registers_per_sm: Option<u32>` (`CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR`)
     - `max_registers_per_cube: Option<u32>` (`CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK`)
     - `register_alloc_granularity: Option<u32>` (warp-level register allocation quantum, e.g. 256 registers/warp on `sm_70+`, queried/derived per `SmArch` in `cubecl-ir/src/devices/cuda.rs`)
     - `max_shared_memory_per_sm: Option<usize>` (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR`)
     - `max_cubes_per_sm: Option<u32>` (`CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR`)
     - `max_units_per_sm: Option<u32>` (`CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`)
  2. Populate these attributes in `sources/cubecl/crates/cubecl-cuda/src/runtime.rs` from CUDA Driver API queries (and leave `None` on targets that lack them).
  3. Upgrade `cubek-compose/src/select/predictor.rs` (`TimePredictor`) with a clean two-stage evaluation:
     - **Physical legality (unchanged):** A candidate is legal iff preparation succeeds (`cube.units <= max_units_per_cube`, `cube.shared_memory <= max_shared_memory_size`, etc.). Legality is NOT conflated with spilling.
     - **Resource-aware occupancy & spill penalty:**
       - Effective per-unit registers rounded up by warp allocation granularity: `plane_regs = align_up(regs * plane_size, reg_granularity)`, `cube_regs = plane_regs * planes_per_cube`.
       - Detect **both** per-unit spilling (`regs > max_unit_register_count`) AND per-cube/SM spilling (`cube_regs > max_registers_per_cube.min(max_registers_per_sm)`). Apply an explicit register-spill memory penalty proportional to excess spilled registers per K-step rather than rejecting legality.
       - Compute `resident_cubes_per_sm = min(max_cubes_per_sm, max_units_per_sm / cube.units, max_registers_per_sm / cube_regs.max(1), max_shared_memory_per_sm / cube.shared_memory.max(1)).max(1)` (using whichever limits are reported as `Some`).
       - Compute active occupancy fraction `occ = (resident_cubes_per_sm * cube.units) / max_units_per_sm` and wave-quantized total waves `waves = ceil(cubes / (sm_count * resident_cubes_per_sm))` so effective compute/memory throughput scales with `waves * resident_cubes_per_sm * sm_count` (capturing tail waves and under-filled skinny grids like `qwen_patch_dw_skinny_tn_bf16`!).
  4. **Analytical qualification gate:** Evaluate the upgraded predictor offline on the preserved 59-candidate exhaustive datasets (`rtx3080-cubek-deep.json`, `rtx3090-cubek-deep.json`) plus a held-out set of additional scoreboard geometries (e.g., `anima_mlp_fwd`, `sdxl_l2_geglu_fwd`, `moss_dw_splitk_tn`, `sdxl_l2_tt`), recording top-1 regret, top-K recall (`K = 1, 3, 4, 6`), shortlist regret, and pure CPU selection latency (`ms`) to empirically determine and lock the shortlist size `K` (expected 4–6).
- **Alternatives considered:**
  - *Hardcoding `regs * units <= 65536` in bridge Python/Rust:* Rejected — Ampere-specific, ignores warp granularity, shared-memory occupancy, and wave quantization.

### Decision 3: Generalized `CompiledComposeLaunch<O, I>` in `cubek-compose` + `TileTensorTemplate` in `cubecl-tile`

- **Choice:**
  1. Add `TileTensorTemplate` (`sources/cubecl/crates/cubecl-tile/src/launch/arg/tensor.rs`) capturing immutable metadata from a `TileTensorLaunch` (`Arc<TileSpec>`, shape, strides, element, `bound_width`, `vector_size`, `required_bytes`, `streaming`, `runtime_map`, plus recursive templates for optional `scales`/`index`/`codebook`) with a safe checked `rebind_handle(&self, handle: Handle) -> Result<TileTensorLaunch, Decline>` that enforces exact byte span and sub-slice alignment before constructing a fresh `TileTensorLaunch`.
  2. Add `CompiledComposeLaunch<O: DestinationLaunch, I: TileOperand = StoredTileOperand>` in `sources/cubek/crates/cubek-compose/src/launch/compiled.rs` (built from `&PreparedLaunch`, `&Client`, and initial bound arguments), keeping `PreparedLaunch` client-independent and cacheable in `StageCacheResolver`.
     - Dispatches `prepare_unchecked::<O, I>` and `launch_prepared_unchecked::<O, I>` across all four canonical scopes (`Unit`, `Plane`, `Cube`, `Hypercube`, including `Scope::PlaneGroup(_) => cube_composition_kernel`).
     - Caches `PartitioningArg` and `CubeCount` for static shapes while supporting dynamic extent updates when `static_sizes == None`.
     - For `Scope::Hypercube`, accepts pre-zeroed `BufferArg` (backed by `ArrivalCounters::kept` / `ArrivalCounters::into_arg()`) and does **not** launch a redundant per-call `zero_counters` kernel.
     - Expose a `PreparedTileDestination` (buffer-backed `TileTensorLaunch` destination) alongside custom sinks (`RecordedWriteDestination`).
  3. Migrate `cubek-reduce/src/kernels/prepared_launch.rs` onto `CompiledComposeLaunch`, keeping all public `cubek-reduce` facade types (`PreparedReduceLaunch`, `PreparedReduceUnboundLaunch`) and ABI/span/cache contracts unchanged.
  4. **Self-resetting arrival-counter concurrency & CUDA graph contract:**
     - `ArrivalCounters::kept(client, stream_id, count)` already keys retained host-zeroed buffers by `(ServiceId, StreamId)` and never frees replaced smaller buffers so earlier captured CUDA graphs stay valid.
     - On a single stream, CUDA stream order guarantees one split-K launch's last-arriving cube resets every counter to `0u32` before the next launch (or next interleaved graph replay on that stream) begins.
     - Across concurrent streams, each stream obtains its own distinct `StreamId` entry in `ArrivalCounters::kept` (zero cross-stream sharing).
     - During CUDA graph capture, a cold miss on a new stream falls back to device-side `zero_counters` into a capture-pool allocation; warm hits reuse the pre-zeroed stream buffer cleanly. Qualify explicitly with multi-stream free-threaded concurrency tests and interleaved two-graph split-K replay tests.
- **Alternatives considered:**
  - *Separate `PreparedMatmulLaunch` and `PreparedConvLaunch` duplicating `prepared_launch.rs`:* Rejected — duplicates ~600 lines per algorithm and misses shared `cubek-compose` bug fixes.

### Decision 4: `RecordedWriteDestination` seam, vectorization, and semantic rounding boundaries

- **Choice:**
  1. Reuse `RecordedWriteDestination` (`cubecl_torch/native/bridge/src/fusion.rs`) for matmul and convolution epilogues by invoking `MatmulTensors::sink_written_in(..., acc_elem, ...)` (and the equivalent conv sink) so `Destination::serve::<E, V>` receives **`E = acc_elem` (`f32`/`f64`/`i32`)**, never a prematurely truncated storage dtype.
  2. Emit the Inductor `store_output` rounding contract explicitly in the recorded epilogue IR generated by `CubeCLTemplateKernel.store_output`:
     - For `addmm` / `baddbmm`: evaluate `alpha * acc + beta * bias` in `acc_dtype` (`f32`).
     - Whenever `acc_dtype != template_output_dtype` and downstream epilogue nodes are fused, emit explicit `cast(acc_dtype -> template_output_dtype) -> cast(template_output_dtype -> acc_dtype)` right after `addmm`/`baddbmm` (matching `select_algorithm.py:1683-1692`) regardless of `emulate_precision_casts`.
     - Downstream fused pointwise ops replay through existing `CubeCLOps` + `precision.py`, automatically honoring `emulate_precision_casts=False` (FP32 registers between ops) vs `emulate_precision_casts=True` (explicit low-precision barriers).
     - Final buffer `store` rounds to destination storage dtype.
  3. **Vectorization & index arithmetic:** In `RecordedWriteDestination` (`fusion.rs`), replace per-lane modulo division on 2D/3D/4D coordinates with pre-decoded line `(row, col_base)` increments (`col = col_base + lane`) and emit vectorized stores when contiguous lanes write contiguous output addresses (fixing the 4–15% scalar-loop overhead seen in the research prototype).
  4. **In-place / aliased residual safety:** When `inplace_buffers=True` aliases a residual input buffer onto the fused output buffer, pass `BufferArg::alias` matching `fused.rs:416-431` so CUDA never emits conflicting `__restrict__` pointers.
- **Alternatives considered:**
  - *Eliding the post-matmul `acc -> bf16 -> acc` boundary (CUTLASS EVT behavior):* Rejected — empirically proven to diverge by `2.4e-3–1.1e-2` from eager & Triton on `(a @ b).to(fp32) + res_fp32`.

### Decision 5: Deferred downstream-fusion-aware realization selection (default mode + `max_autotune`)

- **Choice:** Never decide `cuBLAS/cuDNN vs CubeK template` blindly at lowering time before Inductor's scheduler sees downstream consumers! Use a two-tier **deferred realization** design built on Inductor's `MultiTemplateBuffer` / `Scheduler` boundary:
  1. **Unified deferred buffer (`CubeCLDeferredTemplateBuffer` / `MultiTemplateBuffer` extension):**
     - At lowering time (`mm`, `addmm`, `bmm`, `baddbmm` via `CubeCLChoices._finalize_template_configs`; native NHWC `conv2d` via a minimal lowering hook in `overlay.py`), when a contraction is CubeK-legal, emit a deferred choice buffer carrying `[ExternKernelCaller (cuBLAS/cuDNN), CubeCLTemplateCaller]`.
     - **Important:** Constructing `CubeCLTemplateCaller` is pure metadata (zero NVRTC compilation, zero GPU benchmarking during lowering).
  2. **Scheduler-time resolution — Default mode (`max_autotune=False`, `max_autotune_gemm=False`):**
     - When `Scheduler` evaluates vertical fusion (`can_fuse_vertical` / `speedup_by_fusion` / `finalize_multi_template_buffers`):
       - **Case A — Downstream fusible pointwise epilogue exists:** Check admission + analytical cost heuristic (e.g., CubeK fused template vs `ExternKernelOut + compiled CubeCL epilogue`, factoring in elementwise memory traffic saved by eliminating the intermediate read/write). If advantageous (e.g., cast-to-FP32 residual, residual add, bias+act on bandwidth-bound/medium shapes, or tiny-M `FewRows`), finalize to `CubeCLTemplateBuffer` and fuse the epilogue! Otherwise finalize to `ExternKernelOut` (`inductor_extern`) so the epilogue compiles as a regular CubeCL pointwise kernel!
       - **Case B — No downstream fusible epilogue:** Finalize directly to `ExternKernelOut` (`inductor_extern`) — **EXCEPT** proven analytical CubeK wins where CubeK beats cuBLAS standalone (tiny-M `FewRows` modulation GEMVs `M <= 8` on BF16/FP16). Zero CubeK matmul compilation happens for ordinary standalone cuBLAS GEMMs!
     - Because `ExternKernelOut` is resolved as a standard `inductor_extern` choice (not via `FallbackKernel` or `UnsupportedCubeCL`), `fallback="strict"` succeeds cleanly and provenance distinguishes ordinary vendor execution from fallback.
  3. **Scheduler-time resolution — Competitive `max_autotune` mode (`max_autotune=True` / `max_autotune_gemm=True`):**
     - Lift the `max_autotune` / `max_autotune_gemm` / `mode="max-autotune*"` rejections in `cubecl_torch/inductor/backend.py`.
     - Patch the minimal Triton-only assumptions in `overlay.py` (guard `from triton.compiler.errors import CompilationError` in `scheduler.py:5698`; recognize `CubeCLTemplateCaller` alongside `TritonTemplateCallerBase`/`NVUniversalGemmCaller` in `ir.py` `MultiTemplateBuffer` and `scheduler.py` `speedup_by_fusion` / `finalize_multi_template_buffers`).
     - During `speedup_by_fusion`, benchmark the fused CubeK template (using its top-K analytically shortlisted candidates, cached per `MatmulKey`) directly against **`ExternKernelOut` + compiled CubeCL epilogue** (measured in-process on the GIL-free runtime) and pick the genuinely faster realization!
- **Alternatives considered:**
  - *Deciding at lowering time in `_finalize_template_configs` whether to emit `CubeCLTemplateBuffer` or `ExternKernelOut`:* Rejected — at lowering time, Inductor has not yet built the scheduler dependency graph and cannot know whether a fusible epilogue follows (or whether another consumer blocks fusion).
  - *Requiring `max_autotune=True` for any template fusion:* Rejected — prevents default `torch.compile()` workloads from benefiting from fused epilogues or tiny-M `FewRows` wins.

### Decision 6: Operation-specific zero-extent semantics & `mm_plus_mm` exclusion

- **Choice:**
  1. Fix `client.create_from_slice(&[])` hang in `sources/cubecl` (guard zero-byte slice uploads cleanly as an ecosystem bug fix).
  2. Enforce explicit zero-extent guards at BOTH Inductor lowering/template codegen AND the native bridge wrapper (covering dynamic runtime zeros):
     - `M == 0 || N == 0 || B == 0`: return immediately (zero kernel launches).
     - `K == 0` with non-empty output:
       - `mm` / `bmm`: materialize exact zeros (`0` in `acc_dtype`) and run any fused epilogue through a lightweight compiled CubeCL pointwise epilogue kernel (never invoking CubeK matmul!).
       - `addmm(self, mat1, mat2, beta, alpha)` / `baddbmm`: evaluate PyTorch's exact `K == 0` contract (`0` if `beta == 0` without reading NaN/Inf from `self`, else `beta * self`) in `acc_dtype`, apply the `acc -> output_dtype -> acc` boundary if needed, and run any fused epilogue!
  3. **`mm_plus_mm` investigation conclusion:** Pinned PyTorch `mm_plus_mm.py` is a dual-contraction kernel (`A @ B + C @ D` accumulating into one tile across two sequential `K` loops). It does not map onto single-contraction `cubek-matmul`, and `aten_mm_plus_mm` already lowers cleanly to `add(mm(A, B), mm(C, D))` where the `+` can fuse as a residual epilogue into the second `mm`. Therefore `mm_plus_mm` template fusion is explicitly deferred out of `4x9.14`.

### Decision 7: Native NHWC Conv2d scope, generic destinations, and bias vectorization fix

- **Choice:**
  1. Extend `sources/cubek/crates/cubek-compose/src/prepare/contract/windowed.rs` and `sources/cubek/crates/cubek-convolution/src/kernels/tiled/{binding,prepared,candidate}.rs`:
     - Expose `PreparedLaunch` on `CubeStagedConvPrepared` so conv participates in `CompiledComposeLaunch`.
     - Enable `Destination` / `PreparedSink` (`supports_sink: true`) on `CubeStaged` conv so arbitrary `RecordedWriteDestination` epilogues (bias + SiLU/ReLU/LeakyReLU/residual/cast) fuse in one kernel across forward, `dX`, and `dW`.
     - Fix `windowed.rs:485` so per-channel `bias` uses vectorized bias loads along `CO` instead of forcing `out_width = 1` (eliminating the measured 1.8×–4× bias slowdown).
  2. In `cubecl_torch/inductor/`:
     - Admit native `NHWC` (`channels_last`) Conv2d forward, `dX`, and `dW` across BF16, FP16, and FP32 TF32 into deferred template selection.
     - For `NCHW` inputs, only consider layout-converted CubeK conv when an explicit cost gate shows epilogue fusion savings outweigh `NCHW <-> NHWC` transpose cost (~100–215 µs); otherwise finalize directly to cuDNN (`inductor_extern`). Never require general NCHW performance parity.
     - For FP32 IEEE conv on devices lacking FP32 matrix instructions (Ampere), finalize directly to cuDNN (`inductor_extern`).

## Risks / Trade-offs

- **[Cold NVRTC compile latency (~1.5–1.7 s per `CubeStaged` candidate)]** → Mitigate via the resource-aware occupancy predictor narrowing `max_autotune` to a validated 4–6 candidate shortlist, disk/in-process `MatmulKey` caching, and default-mode deferral avoiding CubeK compilation on unfused standalone cuBLAS GEMMs.
- **[Overlay surface area for `MultiTemplateBuffer` in `scheduler.py` / `ir.py`]** → Mitigate by confining patches strictly to `cubecl_torch/inductor/overlay.py` pinned to PyTorch 2.14.1, reusing Inductor's existing `NVUniversalGemmCaller` extension points rather than rewriting scheduler logic, and keeping the 336-entry manifest check clean.
- **[Hidden `make_addressable` contiguous copy on stride-0 broadcast inputs inside CUDA graph capture]** → Mitigate by checking `is_nonoverlapping()` in the bridge before CubeK admission: materialize stride-0 views on PyTorch's capture-pool allocator when capturing (or refuse capture-unsafe copies cleanly before recording partial state).
- **[Self-resetting split-K arrival counter corruption if a kernel ever traps or streams alias]** → Mitigate by keying retained zeroed buffers strictly per `(ServiceId, StreamId)`, qualifying concurrent free-threaded streams and interleaved two-graph replays, and preserving `ArrivalCounters::kept`'s never-free policy for earlier captured graphs.
- **[Conv `bias` vectorization & generic sink changes in `cubek-compose`]** → Mitigate with full `cubek-convolution` and `cubek-compose` unit/GPU test suites before wiring Inductor conv lowering.

## Migration Plan

Execute in three incremental, reviewable checkpoints (each with green `ruff`, `cargo fmt`, `cargo clippy -- -D warnings`, `manifest_check`, and targeted GPU qualification):
1. **Checkpoint 1 (Ecosystem Foundation):** Reproducible CUDA 13.0 header setup + general resource-aware `HardwareProperties`/`TimePredictor` + analytical ranking qualification on 59-candidate dataset & held-out shapes + `TileTensorTemplate` & shared `CompiledComposeLaunch` (migrating `cubek-reduce` and verifying zero regression across all existing tests & 336 manifest entries) + zero-byte slice fix.
2. **Checkpoint 2 (Matmul Templates + Fused Epilogues + Deferred Selection):** Native bridge matmul/sink integration (`RecordedWriteDestination` vectorization & rounding contract) + `CubeCLTemplateBuffer`/`CubeCLDeferredTemplateBuffer` + default-mode & `max_autotune` selection + zero-extent (`mm`/`addmm`/`bmm`/`baddbmm`) + concurrent/interleaved CUDA graph split-K qualification + dual-GPU benchmark against **cuBLAS + compiled CubeCL epilogue** and Inductor+Triton.
3. **Checkpoint 3 (Native NHWC Conv2d Templates + Full Qualification & Docs):** `cubek-convolution` `PreparedLaunch`/generic `Destination` + bias vectorization fix + native NHWC fwd/`dX`/`dW` & cost-gated NCHW lowering + full dual-GPU qualification (RTX 3080 & RTX 3090) + fork sync (`git subtree push`) and live docs (`docs/architecture.md`, `cubecl_torch/README.md`, `sources/NOTES.md`, `coverage_inventory.{py,md}`).
