# Resumption Audit & Upstream Ecosystem Evaluation (2026-11-30)

This report records the verified local baseline after resuming work on `cubecl_torch` (paused
2026-11-05), audits upstream **CubeCL** (`15135eec` → `51e73bf4` / `a4b5daed`, 162 commits),
**CubeK** (`74921bf4` → `dcda23c6`, 113 commits), **Burn** (`burn-cubecl` & `burn-cubecl-fusion`),
**CUDA-Oxide / Pliron**, and **CuTile / foreign kernel compilation**, and sets the dispositions and
constraints governing the Stages 1–2 dependency migration.

---

## 1. Current State: Production vs. Transitional vs. Historical

| Category | Components | Status & Role |
| --- | --- | --- |
| **Target production architecture** | `docs/architecture.md`, `docs/external_pilot_110426.md`, `cubecl_torch/runtime/bridge.py`, `cubecl_torch/native/bridge/`, `cubecl_torch/inductor/{admission,codegen,bridged}.py`, `sources/{cubecl,cubek}` | Active north star: **Inductor owns semantic schedule/facts; CubeCL/CubeK own physical GPU realization, blueprint inference, and tuning.** `cubecl_torch` owns PyTorch runtime contracts (borrowed streams/storage/allocator, graph capture, aliasing) and semantic lowering. |
| **Transitional implementations** | Native physical catalog (`compiler/plan.py`: 42 native + 11 Welford + 3 `tile_row_sum` plans), dual legality layers (`inductor/legality.py` + `native/src/plan.rs`), separate-process `cubecl-stage0` + `launcher.c`, first-use `inductor/tuning.py`, `mapping="inductor"` (`bridged._inductor_blueprint`), `RecordedBuffer` in `native/bridge/src/fused.rs` | **Frozen as reference and fallback.** Native families retire one at a time once the ecosystem path covers them and passes the Triton floor. `mapping="inductor"` is temporary (`zah.10`). |
| **Historical (read-only)** | `stage0/`–`stage5/`, `fp_hardening/`, pre-2026-10-20 reports (`STAGE5_*`, `cubecl-inductor-investigation.md`) | Frozen reference only; no fixes go there. Pre-2026-10-20 conclusions are history to re-verify, not decided architecture (`pre-consolidation-is-history`). |

### Active Changes at Pause (2026-11-05)

- **`torch-runtime-bridge`**: Groups 1–4 completed earlier; tasks 5.1 (`docs/research/zah.2/upstream-1749.md`) and 5.2 (beads/memory) completed and archived as part of this Stage 0 checkpoint.
- **`fused-reduction-bridge`**: Groups 1–4 and task 5.1 (accuracy band on RTX 3080/3090) complete. Paused before 5.2–6.1 and `zah.11.1` so we do not fix or time the deleted pre-tile `cubek-reduce` stack.
- **Scoreboard qualification**: Core workloads (`sdxl`, `anima`, `optimizer`) plus coverage census workloads (`wan22`, `krea2`, `minimax_h3`, `qwen_image21`, `moss_image`, `kohaku_moss_ops`, `cosyvoice3`). Remaining coverage walls on `sdxl`/`anima`/`optimizer` are symbolic index expressions (`Max()`, provably-positive divisors, multi-dim reductions), transcendentals (`sigmoid`, `erf`, `pow`), `float64` dtypes, and user-visible mutation/aliasing (`4z8.9`).

---

## 2. Verified Local Baseline (2026-11-30)

> Historical measurements from Nov 3–5 are **not directly comparable** to measurements taken today
> without re-running matched pairs under the current driver (`621.14`) and host VRAM load.

### Hardware, Software, and GPU Operating Conditions

- **Host OS / CPU**: Linux `6.18.40.1-microsoft-standard-WSL2`, AMD Ryzen 9 3950X (16C / 32T), 765 GiB free on `/`.
- **GPUs** (CUDA order is reversed from `nvidia-smi` PCI order):
  - `cuda:0` (`nvidia-smi` index 1): **NVIDIA GeForce RTX 3090** (24 GiB, display GPU), driver `621.14`, idle P8 210/405 MHz (boosted P2 1710/9501 MHz), ~33–36°C, ~4.0 GiB host/display VRAM used.
  - `cuda:1` (`nvidia-smi` index 0): **NVIDIA GeForce RTX 3080** (20 GiB, timing GPU), driver `621.14`, idle P8 210/405 MHz, ~37°C, ~9.4 GiB host VRAM used (~10.9 GiB free).
- **Toolchains**: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1`, `ncu 2026.3.1.0 (build 38829034)`, `openspec`.
- **CubeCL venv (`stage0/.venv`)**: Python `3.14.5` free-threaded (**GIL disabled: `False`**), `torch 2.14.1+cu130` (CUDA 13.0 NVRTC), no Triton.
- **Triton reference venv (`/home/imi/Projects/sd-scripts/.venv-wsl`)**: Python `3.14.5` free-threaded (**GIL enabled: `True`** on `import triton`), `torch 2.14.1+cu130`, `triton 3.8.0`.
- **Pinned sources at checkpoint**: CubeCL `15135eec624885ad05b145a722d5b2ba6cde2915`, CubeK `74921bf416885d53b7196d5ed950bdf19488a21d`.

### Verification Gates Executed

| Check | Scope | Result |
| --- | --- | --- |
| Style & lint | `ruff format --check .`, `ruff check .`, `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings` (`native/` & `native/bridge/`) | **PASS** (306 Python files clean; 0 Rust/clippy warnings) |
| OpenSpec validation | `openspec validate torch-runtime-bridge`, `openspec validate fused-reduction-bridge` | **PASS** |
| Native release build | `cubecl_torch/native/build.sh` (`cubecl-stage0`, `libcubecl_torch_bridge.so`, `libcubecl_torch_launcher.so`) | **PASS** (`3m 18s`) |
| `native_matrix` determinism | `cubecl-stage0` vs self | **PASS** (`244 cases: 165 byte-identical, 79 rejected identically, 0 problems`) |
| Full test suite | `stage0/.venv/bin/python -m pytest -q -n 4 cubecl_torch/testing` | **PASS** (`635 passed, 7 skipped, 1 warning in 13m 49s`) |
| Bounded fused-reduction band | `cubek_band {plane,cube_unit,unit} --fused --gpu 3080` (`f32 64×1024`, `f32 8192×1280`, `bf16 8192×1280`) | **EXACT REPRODUCTION** of Nov 5 verdicts (`plane`: in band all 3; `cube_unit`: outside `f32 64×1024`, in band `8192×1280`; `unit`: outside both `f32`, in band `bf16`) |
| Bounded `manifest_check` | `add-bfloat16-1`, `column_sum-bfloat16-256x513`, `transpose_sum-float32-3x4099` | **PASS** |
| Scoreboard smoke | `scoreboard/run_one.py --path cubecl --workload optimizer --on-reject record --device cuda:1` | **PASS** (`status: ok`) |
| `ncu` profiling smoke | `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ncu --metrics gpu__time_duration.sum` on RTX 3080 | **PASS** |

---

## 3. Upstream CubeCL, CubeK, and Burn Developments

Compatible upstream pair verified in `tracel-ai/cubek/Cargo.toml`:
- **CubeK `main`**: `dcda23c633053eb21f074c1935eab3eaa6a0d549` (`0.4.0-pre.3`, 113 commits ahead of `74921bf4`) pins **CubeCL `51e73bf4b9d12ac0c468a9d4b666e861c331c4b9`** (`0.12.0-pre.3`, `#2368` `Projection::flattened`).
- **CubeCL `main`**: `a4b5daedc887740fc88c9f89bcd7e38f771840f7` adds 3 non-breaking bugfix/perf commits past `51e73bf4` (`58893881` `#2364` server capture page fix, `74f0fe63` `#2367` opt PRE host memory, `a4b5daed` `#2373` tile plane overrun fix).

### 3.1 CubeK Reduction Rewrite & Candidate/Tuner Separation

Upstream replaced the entire pre-tile `cubek-reduce` (`components/global/cube.rs`, `ReduceArgs`, `reduce_kernel_virtual`, `BlueprintStrategy::{Forced,Inferred}`) with a **tile-stack reduction architecture** on `cubecl-tile` + `cubek-microkernel::reduce`:

- **Tile-stack routines (`cubek-reduce/src/kernels/routines/`)**:
  - `UnitDirectReduceRoutine` (+ `UnitDirectZeroReduceRoutine`)
  - `PlaneShuffleReduceRoutine`
  - `CubeStagedReduceRoutine`
  - `HypercubeLastArrivalReduceRoutine` (cross-cube split reduction with deterministic last-arrival merge into scratch `ReduceWorkspace`)
  - `HypercubeAtomicReduceRoutine` (cross-cube split reduction with output zeroing + atomic adds)
- **Key PRs**: `#1091` (`27f2e57` reduce microkernels), `#1109` (`24ea8e9` tile-stack reduce), `#1211` / `#1216` (`81e08c6`) / `#1260` (`875a087`) / `#1293` (`82c877f` caller-bound input `launch_unbound<I: TileOperand>` + `Decline`), `#1213` (hypercube atomic/last-arrival), `#1245` / `#1249` (`82cd397` strided rows across lines), `#1250` / `#1254` (`df12274`) / `#1269` (`ReduceKey` → `ReduceBlueprint`, `select.rs` rule), `#1294` (`87ff86f` `KernelEstimate`).
- **Candidate/autotuner separation (`cubek#1289`, `caf59f8` + Burn `#6633` / `#6644`)**:
  - CubeK no longer embeds any autotuner. It exposes pure `ReduceCandidate::list(hw)` (and analogous candidate lists for matmul, RMSNorm, SwiGLU), `candidate.prepared(key)`, `candidate.estimate(key)` (`KernelEstimate`), `candidate.launch(&tensors)` / `candidate.launch_unbound::<I>(&tensors, input)`, and a non-measuring rule selector (`select.rs`).
  - Burn consumes those candidates in `burn-cubecl/src/kernel/reduce/tune/routines.rs` by wrapping `ReduceCandidate::list` in a `TunableSet` ranked by `Predictor::priority_of(candidate.estimate(key), ...)` against a memory `Roofline`, over a `UnitDirect` floor; `burn-cubecl-fusion` then asks `fastest_tuned` for the elected `ReduceCandidate` and calls `launch_unbound` with its `TraceReadTileOperand`.
  - **Significance for `cubecl_torch`**: We can consume CubeK's `ReduceCandidate`s, `KernelEstimate`s, and `select.rs` rule directly — with our **own** qualification and selection policy (offline-qualified rule, predicted-time ranking, or fixed CubeCL tuner) — **with zero dependency on Burn**.

### 3.2 Reusable Prologue & Epilogue Fusion Seams Across Families

Upstream `cubecl-tile` + `cubecl-std` established **two orthogonal, family-wide fusion seams**:
1. **Input / prologue (`TileOperand` + `ErasedTensor<E, ReadOnly>`)**:
   - Currently used across all 5 `cubek-reduce` routines via `ReduceCandidate::launch_unbound<I: TileOperand>`.
   - Burn's `TraceReadTileOperand` (`burn-cubecl-fusion/src/engine/tile/read.rs`) constructs a `View` over its fused read block, wraps it in `ErasedTensor::<E, ReadOnly>::of_view`, and passes it through `GlobalOperand` + `RuntimeGeometry`.
2. **Output / epilogue (`Destination` / `DestinationLaunch` / `SinkLaunch` + `ErasedTensor<E, WriteOnly>`)**:
   - Already wired into **`cubek-matmul`**, **`cubek-rms-norm`**, and **`cubek-swiglu`**.
   - **Not yet wired into `cubek-reduce`**: `cubek-reduce` currently takes a concrete `out: TensorBinding` (so Burn runs fused write blocks in a second elementwise kernel). Extending `sources/cubek/crates/cubek-reduce` to parameterize `Out` over `DestinationLaunch` gives `cubecl_torch` **one reusable `RecordedReadOperand` (`TileOperand`) + `RecordedWriteDestination` (`Destination`) pair across reductions, matmul, RMSNorm, and SwiGLU**, rather than a reduction-only bridge interface.

### 3.3 New Composed Kernels & `cubecl-tile` Primitives

- **`cubek-rms-norm`** (`PlaneRmsNormMicrokernel`, `CubeRmsNormMicrokernel` with `planes ∈ {2,4,8,16}`, `HeldRow` keeping up to `MAX_LINES_PER_UNIT = 16` vector lines in registers for single-read persistent rows, `DestinationLaunch` + `CubeStage`): forward-only today (no backward or saved `rstd` output yet), but `HeldRow` directly demonstrates the register-resident persistent-row mechanism for bead `4z8.39`.
- **`cubecl-tile` algebra (`#2226`)**: `Monoid::{Sum, Prod, Max, Min}` (NaN-preserving floats, `-inf`/`+inf` identities) and `Carrier` trait (`combine`, `identity`, `across`), implemented for scalars/vectors, `Indexed` (argmax/argmin), `TopK`, and `TopValues`, plus `OnlineSoftmax` (`#2069`, `#2284`).
- **`cubecl-tile` refactoring (`#2360`)**: Public facade modules, `Axis` → `Dimension` (`#1201`), `TileTensor::tile_mut` (`#2234`), `Space::with_sizes` made `pub(crate)`. `Procedural` still leaves dynamic axes at `u32::MAX`, evaluates recipes before bounds checks, and asserts scalar width `W == 1`.

### 3.4 CubeCL Runtime, Memory, Compiler, and Autotuner

- **`cubecl#2317` (`a3d38ee`)**: Refactored `cubecl-server/src/memory_management/` (clean separation of reservers, inline `SmallVec` `Taint` removing per-launch heap allocs on the success path).
- **`cubecl#2319` (`27d3348`)**: Imported **host** memory (`cuMemHostRegister`), not external GPU device pointers (`#1749` remains OPEN).
- **`cubecl#2165` (`26f9fb5`)**: Disables NCCL/RCCL multi-GPU transport (`CUBECL_DEVICE_TRANSPORT=off`); unrelated to calling-thread `DeviceHandle` transport.
- **`cubecl#2138` (`139228c`)**: Per-kernel `FloatContraction::Allowed`/`Off` (`#pragma STDC FP_CONTRACT OFF`, `--fmad=false` in NVRTC, guarded `inst_combine`, LLVM fast-math flags).
- **`cubecl#2105` (`4655fdb`)**: Fixed `SRemOp`/`URemOp`/`SMulHiOp`/`UMulHiOp` fold-by-1; earlier commits removed unsound float zero/self folds in `cubecl-ir/src/dialect/math.rs`.
- **`cubecl#2349` (`f3a4e4f`)**: Refuses kernels whose compiled code spills registers (`SpillReport`).
- **CubeCL autotuner (`#2223`, `#2296`, `#2297`, `#2299`, `#2312`, `#2322`, `#2348`, `#2350`–`#2354`)**: Compile-batching independent of patience, L2 `Evictor`, predicted-time ranking, spill rejection, portable tunes (`#2351`), panic containment (`#2296`). Single-launch `sample_once` still uses `ProfileWindow` (CUDA events), so WSL2 microsecond-kernel timing noise remains open.
- **Unmerged upstream PRs to watch**: `#2168` (`-0.0` C++ literal), `#2287` (deterministic shared-memory slice order, `#1878`), `#2202` (skip redundant CUDA context switches), `#2327` (C++ unrolled lane folding), `#2361` (f16 transcendentals in f32), `#2271` (`erf` small-`|x|`), `#2153` (`expm1` small-`|x|`).

---

## 4. Disposition of Local Modifications under `sources/`

See also [`sources/NOTES.md`](../../../sources/NOTES.md) for the compact live table.

### 4.1 `sources/cubecl`

| Local change | Disposition | Action |
| --- | --- | --- |
| `fp`: float zero/self folds & int `% 1` / `mul_hi` folds | **Already implemented upstream** (`#2105`, `math.rs`) | Drop local hunks. |
| `fp`: `inst_combine` unrequested FMA contraction | **Already implemented upstream** (`#2138`) | Drop local hunk; drive `FloatContraction::Off`. |
| `fp`: `FMulRnOp`/`FDivRnOp`, `FmaOp` single-rounding fold, `RoundOp` ties-to-even fold, `LoadOp` `evict_first`/`evict_last`, `cubecl-llvm` `redirect_frem` | **Still necessary** | Rebase onto target CubeCL revision. |
| `fp`: deterministic shared-memory order & `-0.0` C++ literal | **Still necessary (temporary)** | Rebase until upstream `#2287` / `#2168` merge. |
| `bridge`: `FpCompilation` contraction (`--fmad`) | **Superseded upstream** (`#2138`) | Replace with upstream `FloatContraction`. |
| `bridge`: `FpCompilation` division (`--prec-div`) | **Still necessary** | Keep as minimal `prec_div` sibling beside `FloatContraction`. |
| `bridge`: calling-thread transport, bound streams, external GPU memory, caller allocator, `words.rs` capture metadata, `CompilationObserver`, `format_cpp` non-mutation, lazy `connect_element` (`wcx`) | **Still necessary** | Rebase onto `#2317` `memory_management` (cleaner inline `Taint`). |
| `plane-dim`: `PLANE_DIM` → `32` | **Still necessary** | Rebase (`builtin.rs` still emits runtime `warpSize`). |
| `static-sizes`: `with_static_sizes` + const int div/rem-by-zero guard | **Still necessary (split)** | Keep div/rem-by-zero guard unconditionally; re-measure `with_static_sizes` on tile-stack `cubek-reduce` before deciding whether to keep launcher plumbing. |
| `cubecl-tile`: 10-file `Procedural` / `with_sizes` / `accumulated` patch | **Incompatible (`#2360`) / Retire with legacy `tile_row_sum`** | **Do not port** across `#2360` if legacy `tile_row_sum` is retired during Stage 1/2 (see Migration Plan). |

### 4.2 `sources/cubek`

All 6 local CubeK commits modified files deleted in the tile-stack rewrite (`#1109`):

| Local change | Disposition | Action |
| --- | --- | --- |
| `forced-planes` | **No longer needed** | Old `BlueprintStrategy::Forced` validation path is gone. |
| `layout-planning` | **Already implemented upstream (superseded)** | Replaced by `ReduceTensors::unbound` (`Geometry`) + `ReduceCandidate::launch_unbound<I: TileOperand>` (`#1211`, `#1260`). |
| `lanes-first` & `folded-plane-sum` | **Potentially necessary, pending qualification** | `unit_carrier_write_microkernel` still combines lanes at write time, but **measure unmodified tile-stack routines on our band and `ncu` first** before reimplementing. |
| `plane-tree` | **Potentially necessary, pending qualification** | `merged_partials` (`cube/strided.rs`) still loops sequentially over `0..planes`; **measure first** before reimplementing. |
| `unit-elements` | **Potentially necessary, pending qualification** | `CubeStaged` lists `[4, 8]` planes; **measure unmodified routines first** across our qualification classes. Remember: not every candidate must match Triton's speed—we need qualified realizations, competitive performance on at least one qualified candidate per class, and reliable selection. |

---

## 5. Additional Compiler & Runtime Developments

### 5.1 CUDA-Oxide and Pliron-Based Code Generation

- **Verified status**:
  - `NVIDIA/cuda-rust#313` (closed 2026-07-02): CubeCL IR → cuda-oxide bridge proposal.
  - `NVIDIA/cuda-rust#314` (**MERGED** 2026-07-04, active through 2026-11-30): `cuda-oxide-codegen` (`v0.4.0`), `rustc`-independent Pliron `dialect-mir` → `opt`/`llc` → PTX backend under `cuda_oxide_codegen::experimental`.
  - `alejandro-soto-franco/cubecl-cuda-oxide` (`4926fdf9`, 2026-11-17): Early M1 community PoC.
- **Assessment**: **Not suitable as an alternative CubeCL compiler backend.** `cubecl-cuda-oxide` lowers only scalar (`line_size = 1`) `f32` `Tensor::add` + `PlainLayout` `u32` metadata + `terminate!()` on an obsolete pre-Pliron CubeCL rev (`1d628d7`), is **5.6× slower cold** (~192 ms vs ~34 ms NVRTC), shells out to matched-major `opt`/`llc` (LLVM 21/22), explicitly rejects `libdevice` / device-externs in standalone v1 (`!Send`), requires exact-rev lockstep crate pinning, and is CUDA-only. CubeCL already provides in-process Pliron → `pliron-llvm` → LLVM 23 (`cubecl-llvm`) across NVPTX, AMDGPU, and CPU with `libdevice`.

### 5.2 Foreign Kernel Compilation and CuTile Interoperability

- **Verified hardware, `cutile-rs`, and toolchain distinction**:
  - **CUDA Tile IR 13.2 hardware support**: Officially supports **Ampere (`sm_80`, `sm_86`, `sm_87`, `sm_88`)** and **Ada (`sm_89`)** alongside Hopper (`sm_90`, Tile IR 13.3+) and Blackwell (`sm_100+`, Tile IR 13.2+; `sm_107` 13.4+).
  - **`cutile-rs` support**: Verified in `NVIDIA/cuda-rust/cutile-rs/cutile-book/reference/compatibility.md` — `cutile-rs` supports **`sm_86`** at minimum emitted Tile IR **13.2** (foreign tile-library calls `preview$call` require Tile IR **13.5**; `sm_70`/`sm_75` unsupported).
  - **Toolchain requirement**: Requires a CUDA **13.2+** `tileiras` assembler (`CUTILE_TILEIRAS_PATH` or `CUDA_TOOLKIT_PATH`), independent of driver version. Our machine currently has CUDA 13.0 in PyTorch (`torch 2.14.1+cu130`) and Windows CUDA 13.1 on PATH — so running Tile IR locally on our RTX 3080/3090 requires installing a CUDA 13.2+ toolkit.
  - **`dqq` trigger re-evaluation**: **Trigger 2** (CUDA Tile IR supports `sm_86`) is **met at the spec & `cutile-rs` level** (gated locally only on installing CUDA 13.2+ `tileiras` if we later want an `sm_86` matmul/attention reference). **Trigger 1** (`pytorch/pytorch#175311` Inductor `TileKernel` RFC) remains **OPEN** (last updated 2026-08-01). `dqq` stays **DEFERRED** (reference only, not adoption).
- **Verified CubeCL / CuTile integration status**:
  - `tracel-ai/cubecl#1790` (`Feat/cutile launch`): **OPEN DRAFT** (created 2026-10-08, 0 comments, **CONFLICTING** with `main`, never merged; author characterized it in `cuda-rust#1402` as an exploratory prototype).
  - `tracel-ai/cubecl#1282` & `NVIDIA/cuda-rust#1402`: **OPEN**, blocked on 4 CuTile-side gaps (compile-only `cutile-compiler` without CUDA 13 bindgen, stable documented kernel ABI, in-process `tileiras`, LTOIR output).
  - `NVIDIA/cuda-rust#96`: **Inter-kernel** interop (Tile + SIMT kernels sharing stream/buffers) works today (`#1603`, `#1604`, `#1749` merged); **intra-kernel** composition is **not implemented** and gated on `NVIDIA/cutile-python#69` (**OPEN**, Low priority, untouched since 2026-05-14) and LTOIR linking.
- **Architectural verdict**: The `#1790` `CubeKernel::binary()` pattern does **not** simplify our PyTorch runtime bridge (borrowed memory/streams/allocator/capture), and cannot replace intra-kernel Inductor fusion (`TileOperand` + `Destination`). It remains an optional future path only for launching opaque standalone precompiled artifacts through CubeCL's runtime/tuner.

---

## 6. Architectural Principles Governing the Migration

1. **Candidate vs. selection separation**: Distinguish four separate properties:
   - *Candidate correctness* (every admitted candidate satisfies Triton's accuracy band and PyTorch semantics),
   - *Candidate performance* (at least one qualified candidate is competitive with Triton for each class — individual candidates like `UnitDirect` do not need to match Triton on every shape),
   - *Selection quality* (our selector reliably picks a fast qualified candidate within first-call budget),
   - *Workload coverage* (which Inductor semantic shapes/ops the ecosystem lowers).
2. **Respect Inductor's semantic partitioning and split reductions**: When Inductor splits a reduction (e.g., `8192×1280` weight gradient into 32/64 splits), each split stage arrives as its own scheduled kernel with a fixed semantic accumulation partition. CubeK's `HypercubeLastArrival` (deterministic, needs `ReduceWorkspace`) can serve unsplit few-row reductions where appropriate, while `HypercubeAtomic` (non-deterministic float atomic add, requires output zeroing) must **not** silently run where deterministic semantics or Inductor's split partition govern; and we must not double-split a stage-1 kernel that already fills the GPU.
3. **Reusable cross-family fusion seams**: Build `RecordedReadOperand` (`TileOperand` over `ErasedTensor<E, ReadOnly>`) and `RecordedWriteDestination` (`Destination` / `DestinationLaunch` over `ErasedTensor<E, WriteOnly>`) once in `native/bridge` so reductions, matmul epilogues, RMSNorm, and future composed routines share one lowering seam.
4. **No throwaway intermediate compatibility work**: Migrate directly to the compatible `(CubeCL 51e73bf4/a4b5daed, CubeK dcda23c6)` pair on a dedicated branch, and retire transitional code (`tile_row_sum` + 10-file `cubecl-tile` patch, old `sum_rows` / `mapping="inductor"` once qualified) instead of porting redundant layers across breaking refactors.
