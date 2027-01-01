# sources: CubeCL and CubeK, developed here

`sources/cubecl` and `sources/cubek` are CubeCL and CubeK imported with `git subtree --squash`
(one commit per upstream revision; its metadata names the real upstream commit), developed in
this repository like any other code: our changes are ordinary commits touching these folders. We own them: change them as deeply as our needs require; nothing
is expected to be merged upstream. `LOCK.toml` records the upstream revision each last merged.
Burn stays a read-only reference in `.stage0-sources/burn` until we develop from it.

```bash
# Our complete changes to a source, against the upstream revision in LOCK.toml.
python -m cubecl_torch.compiler.source delta cubecl --stat
# Bring in upstream: merge, update LOCK.toml's revision, then the upgrade checks in
# cubecl_torch/README.md.
git subtree pull --squash --prefix sources/cubecl https://github.com/tracel-ai/cubecl main
# Our forks' main carries our history on top of upstream's. Split rebuilds it on the real
# upstream commit the squash names, which may have been garbage-collected here: fetch it first.
git fetch https://github.com/tracel-ai/cubecl "$(python -m cubecl_torch.compiler.source upstream cubecl)"
git subtree push --prefix sources/cubecl https://github.com/enferlain/cubecl main
```

`cubecl_torch/native/build.sh` records each source's state (upstream revision, committed tree,
and a digest of uncommitted changes) next to the binaries it builds. Artifact provenance carries
that record, and the runtime refuses a build whose sources have changed since: rebuild after an
edit.

## What we changed, and why (historical pre-migration baseline, 2026-11-04)

> **Superseded by the 2026-12-01 migration below.** The tables in this section record the original
> pre-tile-stack delta when the patch stacks became commits (2026-11-04, bead `zah.12`, against
> CubeCL `15135eec` and CubeK `74921bf4`). For the **current** live delta on CubeCL `51e73bf4` and
> CubeK `dcda23c6`, see [`## Migration to CubeCL 51e73bf4 & CubeK dcda23c6`](#migration-to-cubecl-51e73bf4--cubek-dcda23c6-2026-12-01-stages-12)
> and [`## Stage 3 qualification fixes`](#stage-3-qualification-fixes-2026-12-01) below. Later changes
> are found with `git log -- sources/`.

### CubeCL

| Change | What it changes |
| --- | --- |
| `fp` | Floating-point fixes in CubeCL's C++ and LLVM dialects and optimizer (see `FP_HARDENING_REPORT.md`) |
| `bridge` | Running on a caller's streams and memory (the `torch-runtime-bridge` change); see below |
| `plane-dim` | Performance fix: the C++ backends lower `PLANE_DIM` to the compiled warp size (32 on CUDA) instead of the runtime `warpSize`, which NVRTC cannot fold. With it, the plane polyfill loops (`plane_sum` as a shuffle tree) unroll, and the unit and plane positions take no runtime division. Unchanged order of operations. Found with ncu on bridged sums (bead `zah.9`) |
| `static-sizes` | Compiling a kernel for its sizes, as Inductor writes static sizes as literals (`StaticSizes` in `KernelSettings` and `KernelId`, set with `with_static_sizes`, taken by macro-generated launches): the launcher records each index (`usize`) scalar and each tensor's shape and strides as it registers them, and the kernel reads them as constants (`Tensor::shape`/`stride` as a select chain on the dimension). Divisions and modulos by sizes fold, and loops over a fixed extent get fixed trip counts. One kernel per set of sizes; the launch still carries every value, so a kernel whose settings lack them is unchanged. Launch APIs are unchanged. The constant folder leaves an integer division or remainder by zero to run time, since a constant size of zero can sit in a branch that never runs (it panicked before; no test, as CubeCL has no source-only kernel-definition harness). Found with ncu on bridged sums: CubeK's generic addressing executed 3× Triton's instructions |
| `cubecl-tile` | Our changes to the tile DSL, formerly a copy in `cubecl_torch/native/cubecl-tile` (bead `f05`): public `Space::with_sizes` and `Partitioning::with_levels`; procedural tiles bounded by runtime extents and served in lines; reads that never evaluate a recipe outside its box; a procedural tile's vector size is its line width; `Accumulator::accumulated`; and more (the commit message lists every file) |

Folding `cubecl-tile` back means CubeK now compiles against our tile changes too (CubeK's reduce
uses `cubek-std`, which uses CubeCL's tile layouts); before, only our descriptor compiler used the
copy. Checked at the migration (2026-11-04): the bridged reduce kernels' sources are identical
apart from the entry name's hash (kernel identity includes the tile types), and their outputs are
bitwise equal on float32 16x4099 and 300x4096 and bfloat16 2048x8192.

### CubeK

Found measuring the bridged `cubek_reduce` sums against Triton's band (`torch-runtime-bridge`
4.2, bead `zah.7`) and time (4.5, bead `zah.9`); results in
`cubecl_torch/testing/results/torch-runtime-bridge.md`.

| Change | Kind | What it changes |
| --- | --- | --- |
| `forced-planes` | Bug | A forced cube blueprint with `use_planes` was validated against `cube_dim.x` (the plane size) instead of `cube_dim.y` (the plane count, as the inferred blueprint lays it out), so only a blueprint with as many planes as the plane size passed. A forced blueprint with `num_shared_accumulators == cube_dim.x` and fewer planes, accepted before, is now refused |
| `lanes-first` | Numerics | `ReduceInstruction::fold_lanes`: in parallel vectorization the cube routine folds each unit's vector lanes (a pairwise tree for `Sum` and `Mean`; others unchanged) before units merge, as Triton reduces a thread's own elements first. Before, the lanes were added last, in order, when they are largest: float32 sums of offset data were 1.12–1.18× Triton's error at any partial count |
| `plane-tree` | Numerics | With `use_planes`, plane 0 merges the plane accumulators with a plane reduction (one per unit, a shuffle tree) instead of adding them in order, as Triton reduces its warps' results. This applies to every cube reduction with planes, inferred or forced, and every instruction (`plane_reduce_inplace`; null accumulators fill the units past the plane count, and ArgMax keeps the lower coordinate on ties). The plane count is bounded by the plane size (validated when forced, clamped when inferred) |
| `unit-elements` | Numerics | `CubeBlueprint::unit_elements`: in parallel vectorization each unit of the cube routine keeps that many elements as separate partials (`max(1, unit_elements / vector_size)` accumulators of consecutive vectors, folded as a tree in the unit), as a Triton thread holds `R0_BLOCK / threads` elements whatever its load width. Validated as a power of two (the in-unit tree), and with bound checks unless the row is a whole number of steps. Inferred blueprints keep 1 (unchanged). Before, a row too narrow-aligned to vectorize (2048×4099) left one partial per unit, 512 where Triton has 2048 |
| `layout-planning` | API | `launch::prepare_reduce_launch_for_layout` and `generate_vector_size_for_layout`: the reduce's launch planning (vectorization mode, output vector axis, vector sizes, `Routine::prepare`) over a `(shape, strides)` layout instead of tensor bindings, with `fuse_on_read` as a parameter, for an input read through a virtual tensor (`cubecl_torch`'s fused reduce, fused-reduction-bridge 3.2; Burn plans its fused reduce from the same public pieces). The binding-based functions delegate to them, unchanged |
| `folded-plane-sum` | Performance | `ReduceInstruction::plane_reduce_folded`: once `lanes-first` has folded a unit's lanes into lane 0 (the others zero), `Sum` reduces across the plane only lane 0 (`plane_sum` of one scalar) instead of every lane of the vector. `Mean` and `Mixed` delegate; every other instruction keeps `plane_reduce_inplace`. Same values: the other lanes are zero throughout |

## The bridge changes and CubeCL's other servers

What each change is, and how CubeCL's HIP, Metal and wgpu servers provide the same thing. Only CUDA
is built and tested. Checked against the sources at the pin, not assumed.

| Change | CUDA (built) | HIP | Metal | wgpu |
| --- | --- | --- | --- | --- |
| **Transport chosen per device** (`cubecl-common` `device/handle/selected.rs`): `set_transport(device, CallingThread)` before the device's first service; a call has run when it returns. Per-handle `blocks()` replaces the static check in collectives. | Used by the bridge | Unchanged: the transport sits above every server | Unchanged | Unchanged; `wasm` builds keep the reentrant transport they already use |
| **Bound streams** (`cubecl-server` `StreamPool::bind`, ids with both top bits set (`StreamId::BOUND_BASE`; per-task ids clear the second)): a caller's stream gets a slot of its own, never shared through `id % max_streams`; `Server::bind_stream[_with]` binds a handle once. Bound streams must outlive the server: device-wide work (cleanup, reports, relocation) reaches them. | `CudaStreamBackend::wrap_stream` around a `CUstream` | `MultiStream` too (`compute/server.rs`): a `HipStreamBackend` wrap of a `hipStream_t`, same shape | `MultiStream` over command queues (`compute/stream.rs` creates them with `newCommandQueue`): a wrap of the caller's `MTLCommandQueue` (PyTorch MPS exposes its `MPSStream` queue) | No `MultiStream`: one queue per device, which `init_device` already takes from a caller's `WgpuSetup` (device and queue); binding means using that setup |
| **External memory** (`Server::register_external` / `unregister_external`, `MemoryManagement` external map, `EXTERNAL_POOL_POS`): a caller's buffer resolved directly, never pooled, moved or freed; it counts as allocated, and no pool claims it. | `GpuStorage` `AllocationKind::External` over a device pointer | Same: `hipMalloc` pointers, the same storage shape (`compute/storage/gpu.rs`) | Buffers are `MTLBuffer` objects, not pointers: the storage takes a buffer handle behind the same calls (the shape cubecl#1749 proposes) | `wgpu::Buffer` objects, likewise |
| **Caller allocator** (`StreamAllocator`, `Server::bind_stream_with`): a bound stream's own device memory from the caller, in `Dedicated` mode so nothing is pooled. | `GpuStorage::with_caller_allocator`, `AllocationKind::Caller` | Same, in place of `hipMalloc` | The allocator returns buffer objects: `allocate` takes a backend handle type rather than `u64` | Likewise, `wgpu::Buffer` |
| **Floating-point compilation per kernel** (`FpCompilation` in `KernelSettings` and `KernelId`, set with `with_fp_compilation`, taken by macro-generated launches): contraction and division precision, part of the kernel's identity. | NVRTC flags `--fmad`, `--prec-div`; the source also leads with them as a comment, so PTX kept by source text is not shared across settings. The LLVM backend refuses a non-default setting | Not applied yet: the HIP compiler ignores the field (only the cache key changes). hiprtc takes clang options (`compute/artifact.rs` builds `--offload-arch`): `-ffp-contract=on/off`, and `-fhip-fp32-correctly-rounded-divide-sqrt` for division | Not applied yet. `MTLCompileOptions` (created in `compute/artifact.rs`) has `mathMode` and `mathFloatingPointFunctions` for both | Not applied yet, and not applicable: WGSL has no switch (naga emits no contraction, and division precision is fixed by the spec), so this compiler should refuse a non-default setting |
| **Compilation observer** (`CompilationObserver`, `Server::set_compilation_observer`): each compiled kernel's exact source and binary. | Reported in `finalize` once assembly succeeded (source and PTX) | Same point in its artifact compiler (source and code object) | Same (MSL and the library) | Same (WGSL and the shader module) |
| **Metadata without host memory on bound streams** (`compute/words.rs`): a launch's dynamic info (shapes, strides) written by a kernel carrying the words in its parameters, so a capture its owner makes records it and nothing reads host memory later. | Used for every bound stream | HIP kernels take parameters the same way (`hipModuleLaunchKernel`): same | Argument buffers (`setBytes`) are recorded by an indirect command buffer: same idea | wgpu has no external capture: not needed |
| **Failures on external memory** (`MemoryManagement` external entries carry `Taint`): a failed launch on a caller's buffer is reported by `check` like any other. | Used by the bridge after every launch | Same, in `cubecl-server` | Same | Same |
| **Logging leaves the compiled text alone**: at the `Full` level only the logged copy goes through `clang-format`. | `compute/artifact.rs` | Has the same replacement (`compute/artifact.rs`, `format_cpp`): same fix | Not affected | Not affected |

## Real issues found upstream

Bugs or gaps in upstream CubeCL/CubeK we found, whether or not we changed them here, so they can
be investigated or reported later (any one can be exported with `git format-patch`).

- **cubecl-tile, procedural tiles on a dynamic axis** set their bound to `u32::MAX` and mask
  nothing; **checked reads evaluate the recipe before testing bounds** (29 out-of-bounds reads at
  2048x4099). Fixed here (the `cubecl-tile` change).
- **Shared-memory allocation iterates a `HashMap`**, so the order of shared slices is not
  deterministic (tracel-ai/cubecl#1878). Fixed here (`fp`).
- **InstCombine contracts multiply and add into fma unasked**, and integer `x % 1` simplifiers
  (tracel-ai/cubecl#1812). Fixed here (`fp`).
- **`PLANE_DIM` lowers to the runtime `warpSize`** in the C++ backends, so plane loops do not
  unroll. Fixed here (`plane-dim`).
- **The constant folder panics on an integer division or remainder by zero.** Fixed here
  (`static-sizes`).
- **A CUDA or HIP context allocates its collective "connect element" when it is created**
  (merged with 15135eec), so a device first used inside a caller's CUDA graph capture fails with
  `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, and the failure poisons the server's lock. Fixed here:
  `CollectiveServer::prepare_connect_element` allocates it in `comm_init`, before joining (which
  keeps upstream's reason for eager allocation: no device fails to allocate after its peers have
  joined), and a device that never joins a group never allocates it. HIP gets the same change
  (not built here; it allocates on the server thread's current device, as the RCCL `join`
  after it does, which assumes one device per server thread). Found by the bridge's
  `test_capture_and_replay[first_in_capture]`.
- **CubeCL's autotuner times single launches with CUDA events**, so microsecond kernels read
  50-80 us and its picks change between runs on this machine (docs/research/zah.11). Not changed
  yet.
- **`cubecl-cpp` `plane_reduce` polyfill reads inactive lanes on non-power-of-two partial warps**
  (observed at CubeCL `51e73bf4` under `cuda-cpp`; `cubecl-core/src/frontend/polyfills.rs:597-606`
  and `cubecl-cpp/src/cuda/plane.rs:31-35`): `while offset < plane_dim_checked()` runs
  `__shfl_xor_sync(__activemask(), acc, offset)` with `offset` stepping through `1, 2, 4, 8, 16`.
  On a 17-thread partial warp (`CUBE_DIM = 17`), lane 16 shuffles with inactive lane 17 at
  `offset = 1`, picking up `0` and corrupting `Max all -inf` to `0` at `offset = 16` (full 32-lane
  warps pass all 9 NaN/inf/-0 cases). Repro:
  `cargo test --manifest-path sources/cubecl/Cargo.toml -p cubecl-tile --features "cubecl/cuda,cubecl/cuda-cpp" --test lib -- tile::monoid::a_plane_keeps_nan_whole_or_partly_launched`
  (`Max all -inf over 17 units: got 0, want -inf`). Not changed here (our kernels always launch
  multiples of 32 threads); tracked on bead `064`.
- **CubeK `cubek-reduce` `setting_launcher.rs` unit test fails to compile** (observed at CubeK
  `dcda23c6`; `sources/cubek/crates/cubek-reduce/src/kernels/setting_launcher.rs:183-226`): missing
  `use crate::kernels::ReduceKey;` and stale `.prepared(&key)` method calls break
  `cargo test --manifest-path sources/cubek/Cargo.toml -p cubek-reduce --lib`. Not changed here
  (integration tests `--test lib` compile and pass 835/835).
- **CubeK `dcda23c6` tile-stack reduction & `select.rs` accuracy/performance gaps**: sequential
  `Monoid::reduce`, `merged_partials`, `UnitDirectReduceMicrokernel`, and serial `UNIT_POS == 0`
  `HypercubeLastArrival` merges; 16-plane register spill in `across_planes`; `PLANE_COUNTS` capped
  at 8 (256 units); unbounded `unit_keeps_up` on `BATCH`; missing `plane_keeps_up`; and `keyed()`
  power-of-4 bucket distortion on `preferred_cube_staged` and hypercube thresholds. Fixed locally
  here (see `## Stage 3 qualification fixes` below).

## Upstream audit (2026-11-30)

Audited upstream **CubeCL** (`15135eec` → `74f0fe63`, 161 commits, `0.12.0-pre.3`) and **CubeK**
(`74921bf4` → `94873a15`, 112 commits, `0.4.0-pre.3`) before upgrading.

### Disposition of local `sources/cubecl` modifications

| Change | Disposition | Evidence at `74f0fe63` |
| --- | --- | --- |
| `fp`: float zero/self folds & int `% 1` / `mul_hi` folds | **Already upstream** | Fixed in `cubecl#2105` (`4655fdb`) and upstream `cubecl-ir/src/dialect/math.rs`. |
| `fp`: `inst_combine` unrequested FMA contraction | **Already upstream** | Fixed via per-kernel `FloatContraction` in `cubecl#2138` (`139228c`). |
| `fp`: `FMulRnOp`/`FDivRnOp`, `FmaOp` single-rounding fold, `RoundOp` ties-to-even fold, `LoadOp` `evict_first`/`evict_last`, `cubecl-llvm` `redirect_frem` | **Still necessary** | Absent upstream (`FmaOp` still folds `a*b+c`, `RoundOp` folds `.round()`, no `_rn` ops/cache hints/NVPTX `frem` libdevice redirect). |
| `fp`: deterministic shared-memory order & `-0.0` C++ literal | **Still necessary (temporary)** | Open upstream PRs `#2287` (`#1878`) and `#2168` are unmerged. |
| `bridge`: `FpCompilation` contraction (`--fmad`) | **Superseded upstream** | Replaced by `cubecl#2138` `FloatContraction` across all backends. |
| `bridge`: `FpCompilation` division (`--prec-div`) | **Still necessary** | Upstream `#2138` covers contraction only; shrink to a `prec_div` sibling. |
| `bridge`: calling-thread transport, bound streams, external GPU memory, caller allocator, `words.rs` capture metadata, `CompilationObserver`, `format_cpp` non-mutation | **Still necessary (rebase onto `#2317`)** | `#2319` imports host memory only; `#1749` (GPU external handles) is still open; `#2165` disables NCCL only; `artifact.rs` still mutates `lowered.source` on `format_cpp`. Rebase onto `#2317`'s cleaner `memory_management` (inline `Taint`). |
| `bridge`: lazy `connect_element` (bead `wcx`) | **Still necessary** | `cubecl-cuda/src/compute/context.rs` still allocates `connect_element` eagerly. |
| `plane-dim`: `PLANE_DIM` → `32` | **Still necessary** | `cubecl-cpp/src/shared/builtin.rs` still emits runtime `warpSize`. |
| `static-sizes`: `with_static_sizes` + const div/rem-by-zero guard | **Still necessary (re-measure `StaticSizes`)** | `cubecl-ir/src/dialect/math.rs` still panics on const int div/rem by zero. Re-measure `StaticSizes` on tile-stack `cubek-reduce` before keeping full launcher plumbing. |
| `cubecl-tile`: `Procedural::within`, safe checked reads, lined recipes, `with_sizes`/`with_levels`/`accumulated`/`first_line` | **Incompatible (`#2360`) / Retire with legacy `tile_row_sum`** | Upstream refactored `cubecl-tile` into facades (`#2360`) and `Axis`→`Dimension`, while `Procedural` still has both bugs. Only legacy `native/src/reduction/tile.rs` uses these; fused reductions move to `TileOperand` + `ErasedTensor`. |

### Disposition of local `sources/cubek` modifications

Upstream replaced the entire pre-tile `cubek-reduce` (`ReduceArgs`, `reduce_kernel_virtual`,
`components/global/cube.rs`, `components/instructions/*`) with the tile-stack rewrite
(`cubek#1091`, `#1109`, `#1211`, `#1213`, `#1249`, `#1289`, `#1293`, `#1294`), plus new
`cubek-rms-norm` (`HeldRow`) and `cubek-swiglu` crates. All 6 local CubeK commits touch deleted
files and must be evaluated conceptually against `cubek-microkernel::reduce`:

| Change | Disposition | Evidence at `94873a15` |
| --- | --- | --- |
| `forced-planes` | **No longer needed** | Old `BlueprintStrategy::Forced` validation path was removed. |
| `layout-planning` | **Already upstream (superseded)** | Replaced by `ReduceTensors::unbound` (`Geometry`) + `ReduceCandidate::launch_unbound<I: TileOperand>` (`cubek#1211`, `#1260`). |
| `lanes-first` & `folded-plane-sum` | **Potentially necessary, pending qualification** | `unit_carrier_write_microkernel` still folds vector lanes at write time via `C::one_row`/`Monoid::reduce`, but do not re-implement before measuring unmodified tile-stack routines against Triton's band and `ncu`. |
| `plane-tree` | **Potentially necessary, pending qualification** | `merged_partials` (`cube/strided.rs`) still loops sequentially over `0..planes` in plane 0; qualify on the new routines first before re-implementing. |
| `unit-elements` | **Potentially necessary, pending qualification** | `CubeStagedReduceMicrokernelSettings::PLANE_COUNTS` is `[4, 8]`; qualify the new routines (including `HypercubeLastArrival` where appropriate) first. Not every candidate needs to match Triton's speed—we need competitive qualified realizations and reliable selection. |

**Remaining upstream fusion gap:** `cubek-reduce` supports fused prologues via `TileOperand`
(`ErasedTensor<E, ReadOnly>`), but still takes a concrete `TensorBinding` output rather than
`cubecl-tile`'s `Destination` (`ErasedTensor<E, WriteOnly>`, already used by `cubek-matmul`,
`cubek-rms-norm`, and `cubek-swiglu`). Wiring `Destination` into `sources/cubek/crates/cubek-reduce`
gives one uniform prologue + epilogue seam.

**Upstream issues status (2026-11-30):** `#1749` (open, active Nov 16), `#1878` (open; PR `#2287`
open), `#1812` (open; partially fixed by `#2105` and float zero-fold removals), `cubecl-tile`
`Procedural` bugs (unfixed), `PLANE_DIM` `warpSize` (unfixed), `connect_element` eager alloc
(unfixed), CubeCL autotuner single-launch event timing (still `ProfileWindow` in `sample_once`,
though `#2322`/`#2348`–`#2354` added L2 `Evictor`, patience, `KernelEstimate` ranking, spill
rejection `#2349`, and portable tunes `#2351`).

## Migration to CubeCL `51e73bf4` & CubeK `dcda23c6` (2026-12-01, Stages 1–2)

Upgraded on branch `migrate/cubecl-cubek-tile-reduce` to the exact upstream-matched pair pinned by
CubeK (`CubeCL 0.12.0-pre.3 @ 51e73bf4b9d12ac0c468a9d4b666e861c331c4b9`, `CubeK 0.4.0-pre.3 @
dcda23c633053eb21f074c1935eab3eaa6a0d549`, recorded in `sources/LOCK.toml`).

### Surviving `sources/cubecl` delta (52 files vs `51e73bf4`)

- **Dropped:** all 10 locally patched `cubecl-tile` files (retired with legacy `tile_row_sum`),
  `#2105` float zero/self folds and int `% 1` / `mul_hi` folds, and local `inst_combine`
  contraction patches (adopted upstream `#2138` `FloatContraction`).
- **Kept / rebased:**
  - `fp`: `FMulRnOp`/`FDivRnOp`, single-rounding `FmaOp` fold, ties-to-even `RoundOp` fold,
    `LoadOp` `evict_first`/`evict_last`, `cubecl-llvm` `redirect_frem`, deterministic shared-memory
    allocation order, `-0.0` C++ literal, const int div/rem-by-zero fold guards.
  - `bridge`: rebased onto `#2317` `MemoryReserver` (`EXTERNAL_POOL_POS = u8::MAX - 3` below
    upstream `IMPORTED_POOL_POS = u8::MAX - 2`, non-panicking `External` lookup/failure handling),
    calling-thread transport, bound streams + caller allocator, `words.rs` capture metadata,
    `CompilationObserver`, lazy `connect_element`, and `precise_division: Option<bool>` sibling to
    upstream `FloatContraction` (`// --prec-div=` appended at end of source so line-1
    `#pragma STDC FP_CONTRACT OFF` is preserved).
  - `plane-dim` (`PLANE_DIM` -> 32) and `static-sizes` (`StaticSizes` in `cubecl-runtime/src/id/kernel.rs`).

### Surviving `sources/cubek` delta (10 files in `cubek-reduce` vs `dcda23c6`)

- **Dropped (all 6 pre-tile patches):** `forced-planes` and `layout-planning` are obsolete/upstreamed;
  `lanes-first`, `folded-plane-sum`, `plane-tree`, and `unit-elements` are NOT pre-applied and remain
  hypotheses to test in Stage 3 qualification on the unmodified tile-stack microkernels.
- **Added (`DestinationLaunch` output seam & generic candidate inspection):**
  - Parameterized `reduce_kernel!` on `O: Destination` (plus `OutV: Size` carrying
    `problem.box_row_count_at_lane_count(blueprint.lane_count)` so strided column reductions pass
    the true output vector width to `Destination::serve`), added `StoredTileDestination`,
    `ReduceRoutine::{dispatch_to, dispatch_carrier_to, launch_to, launch_unbound_to}`,
    `ReduceTensors::{unbound_io, unbound_out}`, and `ReduceCandidate::{launch_to, launch_unbound_to}`.
    `HypercubeAtomicReduceRoutine` returns `Err(Decline::Unserved)` for fused destinations.
  - Added generic candidate inspection methods: `ReduceRoutineProblem::with_unbounded_scratch`,
    `ReduceCandidate::{try_prepare_problem, estimate_problem, requires_workspace, is_atomic}` so the
    bridge enumerates, prepares, estimates, and launches CubeK candidates strictly by opaque name.

## Stage 3 qualification fixes (2026-12-01)

Every change below was justified directly by Stage 3 accuracy-band, `ncu`, generated-CUDA, and host
measurements on the unmodified tile-stack microkernels (results in
`cubecl_torch/testing/results/fused-reduction-bridge.md` and `stage3-*.json`):

### `sources/cubecl` (`cubecl-tile`)
- **Balanced pairwise `Monoid::reduce`** (`crates/cubecl-tile/src/algebra/monoid.rs`): replaced
  left-to-right sequential lane folding (`for j in 0..width`) with a comptime balanced binary tree
  (`reduce_tree`), fixing sequential lane rounding and improving ILP.

### `sources/cubek` (`cubek-microkernel` & `cubek-reduce`)
- **Lanes-first fold before plane shuffle (`Accumulable::across_row`)**
  (`cubek-microkernel/src/reduce/accumulator/{base,values,indexed,top_k,top_values}.rs`,
  `cube/strided.rs`, `plane/line.rs`): for `Values` carriers along `REDUCED` (`row_lanes > 1`),
  folds the `N` vector lanes pairwise per unit first, runs a single scalar `Acc::across(..., Plane)`,
  and places the total in lane 0 with identity in lanes `1..N`. Cuts warp shuffles `4×` (`f32`) /
  `8×` (`bf16`) and fixes offset-data float32 rounding.
- **Balanced across-planes merge with O(1) registers** (`cubek-microkernel/src/reduce/cube/strided.rs`):
  - 1-column `Values` along `REDUCED` (`across_planes_scalar`): stages 1 scalar per plane and merges
    `0..planes` in plane 0 via a `log2(planes)` `UnitShare::Group` butterfly shuffle tree (dropped
    `bf16 300×4096` from `68 regs / 32% occ / 8.13 µs` to `1.02× Triton / 6.50 µs`).
  - Other 1-column single-slot carriers (`across_planes_shuffle`): stages per plane and merges in
    plane 0 via `UnitShare::Group` shuffle tree.
  - Multi-column carriers (`CubeColumnsReduceMicrokernel`, e.g., RMSNorm `wgrad`): replaced
    sequential `for plane in 0..planes` in `merged_partials` with balanced pairwise
    `merged_partials_tree` (flipped `wgrad-f32-64x1024` `planes=8` from `1.052` fail to `0.994` pass).
- **16-plane cube support** (`cubek-microkernel/src/reduce/cube/base.rs`): expanded
  `CubeStagedReduceMicrokernelSettings::PLANE_COUNTS` from `[4, 8]` to `[4, 8, 16]` (512 units on
  32-lane GPUs, matching Triton's 512-thread block on rows ≥ 2048).
- **4-accumulator unvectorized `UnitStridedReduceMicrokernel`** (`cubek-microkernel/src/reduce/read/strided.rs`):
  for unvectorized `N == 1` contiguous `Values` rows (`lines_along == REDUCED`), accumulates into 4
  interleaved accumulators combined pairwise (restoring 2048 accumulators on odd-length rows like
  `2048×4099`, flipping normal `1.042 → 0.986` and offset `1.033 → 1.026` to pass).
- **Cooperative plane-0 hypercube partial merge** (`cubek-microkernel/src/reduce/hypercube/base.rs`):
  for single-slot `Values` carriers, plane 0 of the last-arriving cube reduces `0..parts` strided
  across its lanes and merges via `C::across_row`, replacing serial `UNIT_POS == 0` accumulation.
- **Pairwise oct-tree accumulation in `UnitDirectReduceMicrokernel`**
  (`cubek-microkernel/src/reduce/unit/base.rs`): for single-slot non-indexed `Values` carriers,
  reduces 8-line octs via a balanced pairwise tree (`q0 = (v0+v1)+(v2+v3)`, `q1 = (v4+v5)+(v6+v7)`,
  alternating `acc0`/`acc1` + pairwise 4-line remainder), eliminating `UnitDirect`'s float32 serial
  accumulation bias (`131072×32`: `1.1127 → 1.0037`; `8192×64`: `1.2772 → 0.9975`, both passing
  Triton's band with zero speed regression).
- **Zero-tuning selection rule (`select.rs` + `candidate.rs`)** (`cubek-reduce/src/kernels/select.rs`):
  exposed `ReduceCandidate::select_by_rule`, bounded `unit_keeps_up` for `BATCH` (strided)
  reductions (`reduced_extent <= lanes`), added `plane_keeps_up` so long rows prefer multi-plane
  `cube-staged`, set `MIN_HYPERCUBE_EXTENT = 32_768` (checked on unbucketed `problem.reduced_extent()`
  at the measured crossover between 16-plane `cube-staged` and workspace-backed `hypercube`,
  avoiding double-splitting Inductor's 8192-wide split stages and unnecessary ~2 µs workspace zeroing),
  and added `preferred_cube_staged` prepared directly against `problem` (`planes=16` for contiguous
  rows ≥ 2048, `planes=8` for ≥ 64, `planes=4` below).

### Ecosystem test verification (2026-12-01, CUDA 13.0 `cuda-cpp`)
- `cubek-microkernel` reduce CUDA tests (all microkernels, carriers, and operations: `Sum`, `Mean`,
  `Prod`, `Max`, `Min`, `MaxAbs`, `Any`, `All`, `ArgMax`, `ArgMin`, `TopK`, `TopValues`):
  **680 passed, 0 failed**.
- `cubek-reduce` integration CUDA tests (`int_mean`, `logical`, `nan_extrema`, `plane_reduction`,
  `reduce_dim`, `rows_one_value_long`, `strided_output`, `topk_*`, `with_indices_validation`,
  `argtopk_shared_memory`, `empty_output`, `matrix`, including `rule::`): **835 passed, 0 failed**.
- `cubecl-tile` CUDA tests (`tile::monoid`, `tile::reduce`, `tile::argmax`, `tile::indexed`,
  `tile::edge_identity`): **68 passed, 1 failed** (`a_plane_keeps_nan_whole_or_partly_launched` on a
  17-thread partial warp — pre-existing upstream `cubecl-cpp` `plane_reduce` `__shfl_xor_sync`
  polyfill reading inactive lane 17, unrelated to local changes; full 32-lane warp passes all 9
  NaN/inf/-0 cases).

## Composed reductions (`composed-reduction-bridge`, Section 1)

Added ecosystem-owned generic composed-reduction primitives and routines in `sources/cubek`
without modifying `cubek-rms-norm`'s API or behavior:

- **`cubek-microkernel::compose`** (`crates/cubek-microkernel/src/compose/{mod,traits,held,ownership}.rs`,
  gated behind existing `reduce` feature):
  - Stage-hook traits (`ComposeStage0`, `ComposeOuterStage`, `ComposeStage1`), `Stage0Output`, and
    `HeldLineFamily` (`VectorHeldFamily`, `HeldPair`/`VectorPairHeldFamily`, `NoHeldFamily`) so
    both typed Rust callers and dynamic IR bridges carry arbitrary live slots across barriers.
  - Generalized `HeldRow<T>` backed by compile-time SSA `Sequence<T>` (no local-memory array
    indexing) and `ComposeHeldShape` enforcing `MAX_LINES_PER_UNIT = 16` and conservative
    `MAX_HELD_REGISTERS = 64` (verified 0 local-memory load/store sectors via `ncu` on RTX 3080
    through `D = 8192` on 2-slot `rms_dx`).
  - Balanced cooperative row-ownership microkernels across all four topologies (`Unit`,
    `CubeGroups` with sub-plane `Shuffles` and portable `Halving`, `Plane`, `Cube`) in both
    `HeldRow` and `Streaming` modes, reusing `cubek-reduce`'s `Accumulable::across_row`, balanced
    pairwise trees, and plane-0 warp-shuffle merges (`cube_reduce_and_outer`) with leader-executed
    `OuterStage` and convergent `outer_live` broadcast.
- **`cubek-reduce::compose`** (`crates/cubek-reduce/src/compose/{mod,problem,prepared,kernels,candidate,select}.rs`):
  - `ComposeRoutineProblem`, `ComposePrepared` (with `PartialEq` compilation-blueprint
    deduplication for `prepared_group`), `KernelEstimate`, opaque `ComposeCandidate::list(hw)` /
    `try_prepare_problem` / `estimate_problem` / `launch`, and zero-tuning
    `ComposeCandidate::select_by_rule(hw, problem)` transitioning across `Unit`, `CubeGroups`,
    `Plane`, `Cube` (`HeldRow` -> `Streaming` on register/line budget decline), and portable
    `Halving` on devices without a committed plane width.
  - CUDA integration suite (`crates/cubek-reduce/tests/compose.rs`): 7/7 passed on CUDA 13.0
    (exact small-integer sweep across all 8 routine families, `Halving` GPU verification, `D = 1`
    and `MaxAbs` `read_map()` verification, `select_by_rule` device-fixture invariant, uneven and
    long extents `D ∈ {37, 64, 773, 1024, 4096, 8192}` on dual-scope row-centering and 2-slot
    `rms_dx` with canary bounds checks, `ncu` 0-spill check on RTX 3080).

### Section 4 qualification fixes (2026-12-04)

Measured during dual-GPU qualification of the replayed Inductor composed-reduction kernels
(`cubecl_torch/testing/results/composed-reduction-bridge.md`):

- **`sources/cubecl`** (`crates/cubecl-cpp/src/shared/branch.rs`, `crates/cubecl-core/src/frontend/polyfills.rs`, `crates/cubecl-tile/src/algebra/carrier.rs`):
  - Emitted `\n#pragma unroll 1\n` on `RangeLoopOp` whenever the enclosing block contains `>= 2`
    memory-touching `RangeLoopOp`s (multi-pass streaming kernels). Prevents NVRTC/`ptxas` from
    auto-unrolling Pass-1 and Pass-2 loops and hoisting live address/value temporaries across the
    inter-pass `__syncthreads()`, which previously caused `128`-register saturation and `165K–1.46M`
    local-memory spill sectors on long streaming `rmsnorm_dx` rows (`256×16384`: `128 → 41 regs`,
    `0` local-memory spill sectors).
  - **Descending butterfly XOR shuffle order (`polyfills.rs::plane_reduce`, `carrier.rs::across_group`):**
    Reversed butterfly warp-shuffle offsets from ascending (`1, 2, ..., half`) to descending
    (`half, half/2, ..., 1`, matching Triton/CUB) so non-power-of-two / partial-tail rows fold the
    heavier active prefix onto the lighter/empty tail on the first step instead of building an
    unbalanced `32 + 16` summation tree (`rmsnorm_fwd f32 16384×48` `CubeGroupsHeld units=8`,
    `PlaneHeld`, and `CubeHeld`).
- **`sources/cubek`** (`cubek-microkernel::compose` & `cubek-reduce::compose`):
  - **Cube-occupancy-aware held-register budget (`held.rs`, `candidate.rs`):** Added
    `ComposeHeldShape::fit_with_storage` and `max_held_registers_for_cube` scaling the per-unit
    held register ceiling by `units_per_cube` (`>=1024`: `16`, `>=512`: `32`, `>=256`: `48`,
    `<=128`: `64`, matching `__launch_bounds__` register budgets) and accounting for unpacked 16-bit
    slot register pressure (`storage_bytes < 4`). Added `planes = 32` (`1024` threads/cube) to
    `ComposeCandidate::list` for long streaming rows (`extent >= 8192`).
  - **Reverse Pass-2 streaming traversal & FMA-preserving Pass-1 scalar lane fold (`ownership.rs`):**
    Reversed `streaming_strided_pass2` iteration order (tail first, then `full_steps - 1` down to
    `0`) so Pass 2 consumes Pass 1's L1/L2-resident tail before LRU eviction. In `held_pass1` and
    `held_pass1_active`, folded each line's `N` vector lanes via `Monoid::reduce` inside the active
    guard and assigned `i = 0..3` directly to scalar accumulators `acc0..acc3` (eliminating
    vector phis across `if row_active` / tail guards and `0.0 + x*x` FMA blocks while cutting
    Pass-1 accumulator registers from `4 * N` to at most `4`).
  - **Zero-tuning selection refinements (`select.rs`):** Restricted `UnitHeld`/`UnitStreaming` on
    SIMT warps to ultra-short rows (`lines < min_sub_plane_group`, i.e., `<= 3` lines) so rows
    with `4..31` lines use coalesced `CubeGroups` instead of strided 32-sector/request warp
    accesses; ordered `ordered_sub_plane_units` descending (`units <= lines`, 1–2 lines/unit for
    full coalescing and minimal registers); tightened `PlaneHeld`/`PlaneStreaming` from
    `lines <= lanes * 4` to `lines <= lanes * 2`; and added `32` first in `stream_order` for
    `extent >= 8192`.

## Multi-reduction composition (`multi-reduction-compose`, Milestone 2A)

Generalized `cubek-microkernel::compose` and `cubek-reduce::compose` from Milestone 1's fixed
single-barrier 3-trait hook trio to a barrier-indexed, coupled-ready `ComposeProgram` contract:

- **Task 2.1 (ecosystem `ComposeProgram` contract & `Cube` vertical slice):**
  - Replaced `ComposeStage0` / `ComposeOuterStage` / `ComposeStage1` / `Stage0Output` with
    `ComposeProgram`, `ComposeSpec`, `BarrierSpec` (`outer_word_offset`, `outer_live_words`),
    `ReduceItemSpec` / `ReduceItemKind` (`input_arity`, `result_arity`, scalar `Sum`/`Mean`/`Prod`/
    `Max`/`Min`, extensible to future coupled `Welford` projections without redesign),
    `HeldSlotSpec`, and `RetentionSummary`.
  - Added `HeldRow::get_mut` for in-place cross-barrier dead-slot reuse and
    `ComposeHeldShape::fit_for_compose` accounting for parallel accumulator (`M_k > 1`) and
    persistent `outer_live_words` register overhead.
  - Generalized `cube_compose_held_microkernel` and `cube_compose_streaming_microkernel` to
    arbitrary `K >= 1` barriers, `M_k >= 1` parallel scalar reductions per barrier (sharing one
    `Shared<[Acc]>` slab of `planes * max_result_arity` and one `sync_cube()` per barrier), and
    optional final `PerElement(K)` stages (`has_final_element_stage = false` skips the final pass
    and redundant final `sync_cube()`).
  - Verified with `cubek-microkernel --lib compose` (3/3) and `cubek-reduce --features cubecl/cuda
    --test compose` (11/11: all Milestone 1 `K = 1` tests plus `K = 2` Softmax dead-slot reuse,
    `K = 2` exact small-integer two-pass variance, `K = 1, M = 2` parallel `[Min, Max]` with
    `NaN`/`±inf` propagation, and `K = 2` outer-only LogSumExp).
- **Task 2.3 (`Unit`, `CubeGroups` `Shuffles` + `Halving`, `Plane` topologies & `select_by_rule`):**
  - Generalized `unit_compose_{held,streaming}_microkernel` (adding `streaming_unit_pass_barrier`),
    `plane_compose_{held,streaming}_microkernel` (`plane_barrier_reduce_and_outer`, 0 shared mem,
    0 `sync_cube()`), and `cube_groups_compose_{held,streaming}_microkernel` (`Shuffles` and
    portable `Halving` reusing one shared slab `groups * units * max_result_arity` +
    `(groups * max_broadcast_words).max(1)` across all `K` barriers with `sync_cube()` when
    `bcast_words > 0 || !is_last_barrier`).
  - Removed the vertical-slice non-Cube gate in `candidate.rs::prepare_setting` and allowed
    multi-barrier/recompute `CubeHeld` selection in `select.rs` to escalate to `planes = 32` when
    `planes = 16` declines registers.
  - Verified all applicable candidates across all 4 topologies (`Unit`, `CubeGroups` `Shuffles` +
    `Halving`, `Plane`, `Cube`, both `HeldRow` and `Streaming`) on `K = 2` Softmax, `K = 2` exact
    small-integer variance, `M = 2` parallel `[Min, Max]` + NaN propagation, and `K = 2` outer-only
    LogSumExp (`cubek-reduce --features cubecl/cuda --test compose`, 11/11), plus `select_by_rule`
    across all 6 device fixtures (`m2_pro`, `wgpu_no_subgroups`, `rdna_range`, `cpu_12`, `lanes_4`,
    `lanes_128`).
- **Task 4.1–4.2 (Section 4 dual-GPU qualification fixes):**
  - **`sources/cubecl`** (`crates/cubecl-opt/src/passes/inst_combine.rs`): extended `InstCombinePass`
    to contract same-block multi-use `FMulOp` products into `FmaOp` (preferring single-use products
    and preserving exact `p - p` self-subtraction; keeping `FMulOp` alive if still used). Matches
    LLVM/Triton on shared products such as `dyw = dy * w` feeding both `sum(dyw)` and
    `sum(dyw * xhat)` in `layernorm_dx`, replacing `fadd` with same-cost `fma` without extending
    cross-block live ranges.
  - **`sources/cubek`** (`cubek-microkernel/src/compose/{ownership,held}.rs`,
    `cubek-reduce/src/compose/{candidate,select}.rs`):
    - Sized `HeldRow` private accumulators in `held_pass_barrier` / `held_pass_barrier_active` (and
      `held.rs` budgeting) to `1` (`n_lines <= 3`), `2` (`n_lines <= 7`), and `4` (`n_lines >= 8`),
      cutting accumulator register usage and lifting `layernorm_dx D = 773` from `1.0017×` (`p_mean
      = 0.007`) to `1.0000×` (`9443` wins vs `9434` losses on 20,480 rows).
    - Added `units = 2` to `sub_plane_group_units` (100% coalesced 2-thread groups for 2-line rows)
      and `ComposeHeldShape::fit_for_barriers` (allowing up to `96` held regs on small `<= 128`
      thread cubes when `barrier_count >= 2`, avoiding `3×` streaming DRAM passes; cut
      `high_live9_softmax-bf16-65536x16` from `4.104×` to `1.085×` on 3080 / `1.017×` on 3090 and
      `8192x256` from `2.209×` to `1.021×` on 3080 / `0.997×` on 3090 with 0 spills).
    - Keyed `CubeHeld` and `CubeStreaming` plane selection in `select.rs` on 16-byte memory
      transactions (`mem_lines = ceil(extent * elem_bytes / 16)`) rather than raw element count
      (eliminating 50% idle warps on `bf16 D = 1024`: `log_softmax` `1.559× -> 1.129×` 3080 /
      `0.978×` 3090, `logsumexp` `1.477× -> 1.021×` 3080 / `1.059×` 3090, `minmax_norm` `1.358× ->
      1.119×` 3080 / `1.178×` 3090, `cosine_sim bf16 D = 8192` `1.194× -> 1.105×` 3080 / `0.954×`
      3090).

## Coupled Welford carrier (`welford-compose-carrier`, Milestone 2B, bead `8im`)

- **Task 1.1 (`sources/cubecl` `crates/cubecl-tile/src/algebra/welford.rs`, re-exported as `cubecl_tile::Welford`):**
  - Added first-class coupled `Welford<E: Numeric, N: Size>` (`mean`, `m2`, `weight`, comptime-asserting float `E`) alongside `Indexed`, `TopK`, and `TopValues`:
    - `identity()` (`(0, 0, 0)`), `single(x)` (setting `m2 = NaN` when `x` is `NaN` so `D = 1` singletons and single active lanes propagate `NaN` to both `mean` and `m2`), `from_partial(mean, m2, weight)` (sanitizing zero-weight partials to `(0, 0, 0)` regardless of payload and propagating `NaN` from `mean` to `m2` on non-empty partials),
    - `accumulate_value(x)` (Triton-form post-peel incremental update),
    - `combine(lhs, rhs)` (exact zero-weight partial identity semantics for `mean`, `m2`, and `weight` in both operand positions across valid/dirty/nonfinite payloads, equal-mean `delta = 0`, and Triton's left-to-right `((delta * delta) * w_a) * ratio` product),
    - balanced pairwise `reduce_lanes()`, and descending butterfly XOR `across(share)` with leader broadcast (`plane_broadcast(..., 0)` / `plane_shuffle(..., UNIT_POS_PLANE & !unit_bits)`).
  - Verified with `cargo test --manifest-path sources/cubecl/Cargo.toml -p cubecl-tile --features cubecl/cuda --lib algebra::welford`.
- **Tasks 2.1–2.2 (`sources/cubek` `Cargo.toml`, `cubek-microkernel/src/compose/{traits,held,ownership}.rs`, `cubek-reduce/src/compose/candidate.rs`, `cubek-reduce/tests/compose.rs`):**
  - Added `[patch."https://github.com/tracel-ai/cubecl"]` in `sources/cubek/Cargo.toml` pointing to `../cubecl/crates/{cubecl,cubecl-common,cubecl-environment,cubecl-ir}` so standalone `cubek` builds resolve local `cubecl::tile::Welford`.
  - Extended `ReduceItemKind` with `WelfordReduce` (`input_arity = 1`, `accumulator_state_arity = 3`, `result_arity = 3`) and `WelfordCombine` (`input_arity = 3`, `accumulator_state_arity = 3`, `result_arity = 3`), explicitly distinguishing internal `accumulator_state_arity` from projected `result_arity` and adding coupled accumulator + working-temporary register accounting for both `HeldRow` (`ComposeHeldShape::fit_for_spec`) and `Streaming` (`fits_streaming_registers` with `max_streaming_registers_for_cube`), preserving Milestone 1/2A scalar-only formulas bit-for-bit.
  - Generalized all four ownership topologies (`Unit`, `CubeGroups` `Shuffles` + portable `Halving`, `Plane`, and `Cube`) in both `HeldRow` and `Streaming` modes to accumulate `Welford<Acc, N>` per vector lane (`N > 1`) or `1/2/4` independent scalar chains (`N == 1`) with compile-time/peeled first-element initialization (`RangeLoopOp` streaming loops in `ownership.rs`, plus walking enclosing `IfOp`s in `sources/cubecl/crates/cubecl-cpp/src/shared/branch.rs::is_multipass_streaming_loop` so multi-pass streaming kernels emit `#pragma unroll 1`), single post-loop `reduce_lanes`, leader-broadcast `across`, and `max_result_arity`-sized shared slabs reusing the single `sync_cube()` per barrier; co-resident `Scalar` items inside mixed barriers keep `Vector<Acc, N>` lanes for balanced fold order.
  - Verified with `cubek-microkernel --lib compose` (4/4), `cubek-reduce --features "cubecl/cuda,cubecl/cuda-cpp" --test compose` (14/14 covering all 8 topology/retention prefixes, portable `Halving`, `D = 1` singleton `NaN`/`±inf`, short/sub-plane `WelfordCombine` `32x3`/`32x5`/`8x37`, mixed `Sum + WelfordReduce`, `K = 2` `WelfordReduce -> Sum`, and `select_by_rule` across all 6 device fixtures), and `cubecl-torch-bridge --lib composed` (13/13 covering `layernorm_fwd_welford_train_{f32,bf16}`, `var_mean_welford`, `welford_plus_sum`, end-to-end `group_norm_stage0 -> group_norm_stage1`, `var_mean_stage1`, and short rows `D = 1, 5, 31, 33`).
- **Tasks 4.1–4.2 (Section 4 dual-GPU qualification fixes):**
  - **`sources/cubecl`** (`crates/cubecl-tile/src/algebra/welford.rs`): changed `Welford::single(x)` to set `m2 = x - x` (exact `0.0` for finite `x`, `NaN` for both `NaN` and `±inf` in 1 instruction, preserved by `cubecl-ir`), fixing 1-pass `all -inf` (`D = 1280`) returning finite `rstd` and matching PyTorch eager `var_mean([-inf])`, float64, and Triton `rstd`.
  - **`sources/cubek`** (`cubek-microkernel/src/compose/{ownership,traits}.rs`, `cubek-reduce/src/compose/select.rs`):
    - Added scalar-weight `WelfordReduce` streaming path (`Sequence<RuntimeCell<Vector<Acc, N>>>` for `mean`/`m2` + single scalar `RuntimeCell<Acc>` `w_count`, saving `N - 1` live registers so `bf16 N = 8 D = 16384` `planes = 32` Streaming compiles with `0` spills) and replaced `N` vector FP32 divisions (`delta / w_vec`) with one scalar reciprocal (`1 / next_w`) and `N` FMAs.
    - Added single-line immediate fold (`lines_per_unit == 1`, `pack_coupled_single_line` / `fold_coupled_single_line_into_cells`) so single-line barriers never hold per-item vector accumulators simultaneously across items, plus accurate `lines_per_unit <= 2` register accounting in `traits.rs::held_extra_acc_and_temp_regs`.
    - Added pairwise `lines_per_unit == 2` `Welford::combine(cur, Welford::single(x))` (`accum_coupled_combine_line`) eliminating online `b - mean` offset cancellation (lifting 3090 `2048x4096-offset` to `20,480`-row PASS beating `native_only`), and tuned Welford `held_order` in `select.rs` to keep `planes <= 16` (`block <= 512`, 100% Ampere occupancy = 3 blocks/SM) for `D = 4096/8192` and `planes = 8` for `D = 1280`, eliminating `planes = 32` occupancy drops (`0` local-memory spills across all 26 workloads on both RTX 3080 and RTX 3090).

## Warm runtime dispatch hot-path fixes (`warm-runtime-dispatch`, Task 4.1, bead `17v`)

- **`sources/cubecl` (`crates/cubecl-runtime/src/id/info.rs`):**
  - Cached `type_id: TypeId` and precomputed `stable_hash: StableHash` (`u128`) inside `Info::new`, making `Info::hash` O(1) (identical hash output to prior `dyn_type_id` + `StableHasher`) and allowing `Info::eq` to short-circuit on `type_id`, `stable_hash`, and `Arc::ptr_eq` while still checking `dyn_eq` on hash collisions. Applies uniformly across all CubeCL backends (CUDA, HIP, Metal, wgpu, CPU).
- **`sources/cubecl` (`crates/cubecl-cuda/src/compute/{modules.rs,context.rs}`):**
  - Moved `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` from `CudaContext::execute_task` (per launch) to `CudaModules::load` (once per loaded function when `artifact.shared_mem_bytes > 0`, matching Triton's load-time placement).
  - *Platform counterparts (verified in source):*
    - **HIP (`cubecl-hip`):** `HipContext::execute_task` (`crates/cubecl-hip/src/compute/context.rs`) already passes `kernel.shared_mem_bytes as u32` directly to `hipModuleLaunchKernel` with no per-launch `hipFuncSetAttribute`; if extended dynamic shared memory attributes are added later, they belong in `HipModules::load`.
    - **Metal (`cubecl-metal`):** Threadgroup memory is statically declared in MSL and validated at pipeline creation (`crates/cubecl-metal/src/compute/artifact.rs`), with no per-dispatch attribute call.
    - **wgpu (`cubecl-wgpu`):** Workgroup storage is statically declared in WGSL and baked into `ComputePipeline` creation, with no per-dispatch attribute call.
- **`cubecl_torch/native/bridge/src/composed.rs`:**
  - Precomputed stage operation JSON strings once in `ComposedBody::new` as `Arc<str>` (`BarrierOpsJson`, `final_{held,streaming}_ops_json`) and changed `BarrierProgramSpec`/`FinalProgramSpec` JSON fields from `String` to `Arc<str>`, eliminating per-launch `serde_json::Value` tree cloning and JSON serialization in `launch_with_aligns` while preserving identical `ProgramSpec` hashing.

## Ecosystem-native prepared launch architecture (`warm-runtime-dispatch`, Tasks 4.3–4.4, bead `17v`)

- **`sources/cubecl` (`cubecl-ir`, `cubecl-runtime`, `cubecl-core`, `cubecl-macros`, `cubecl-tile`, `cubecl-cuda`):**
  - Added value-owned `PreparedKernel` (`Clone + Debug + Send + Sync`) and `Server::prepare_kernel` / `Server::launch_prepared` + `Client::prepare_kernel` / `Client::launch_prepared` (`crates/cubecl-runtime/src/{server/base.rs,client.rs,id/kernel.rs}`):
    - Single portable `Server` default returns `PreparedKernel::Fallback` (wrapping `Arc<dyn CubeKernel>` + cached `KernelId` + `&'static str` name so fallback launches skip rebuilding `Info`) and delegates `launch_prepared` to `self.launch(...)` — zero duplicated handle tables across HIP, Metal, wgpu, or CPU.
    - `CudaServer` (`crates/cubecl-cuda/src/compute/server.rs`) overrides `prepare_kernel` (binding `ctx.unsafe_set_current()?` then `ctx.load_kernel(...)`) to return `PreparedKernel::Backend` carrying `CudaPrepared { compiled: CudaCompiledKernel }`, and `launch_prepared` dispatches via the shared `dispatch_loaded` / `launch_checked` pipeline (preserving `MultiStream`, `CallerAllocator`, `ContextGuard`, `WriteScoped`, `KernelLoader`, `CompilationObserver`, `FpCompilation`, stream capture, and tainting on wrong device/payload).
  - Added `NarrowBindings::is_subset_of`, `KernelId::is_kernel<T>`, `KernelLauncher::{new_prepared, prepare, launch_prepared<K>}`, `TileTensorLaunch::new_shared`, and macro-generated `prepare` / `unsafe fn launch_prepared` (`#[cube(launch)]`) and `prepare_unchecked` / `unsafe fn launch_prepared_unchecked` (`#[cube(launch_unchecked)]`) in `cubecl-macros` — omitting pure non-`#[define]` `#[comptime]` parameters on prepared launches, skipping `KernelStruct`/`Info::new`/`KernelId` construction, and enforcing O(1) kernel type identity, `ExecutionMode` parity, `narrow_bindings` subset safety, and `static_sizes` equality before enqueueing.
  - *Platform counterparts (compile-checked `cubecl-wgpu`, `cubecl-cpu`, `cubecl-tile`):*
    - **HIP (`cubecl-hip`), Metal (`cubecl-metal`), wgpu (`cubecl-wgpu`), CPU (`cubecl-cpu`):** Automatically work today through `Server`'s single portable `PreparedKernel::Fallback` default without any backend boilerplate; any backend can later specialize `prepare_kernel` / `launch_prepared` with its own compiled executable payload (`HipCompiledKernel`, `MTLComputePipelineState`, `wgpu::ComputePipeline`) without changing callers.
- **`sources/cubek` (`crates/cubek-reduce/src/{error.rs,kernels/prepared_launch.rs,kernels/candidate.rs,kernels/setting_launcher.rs,compose/candidate.rs}`):**
  - Added `PrepareLaunchError` (`Declined(Decline)` | `Server(ServerError)`), `PreparedReduceLaunch` (safe stored-buffer launcher across all 5 routines including two-kernel zeroed `HypercubeAtomic` and workspace-checked `HypercubeLastArrival`, checking byte spans and sub-slice alignment on every launch), `PreparedReduceUnboundLaunch<I, O>` (custom `TileOperand` + `DestinationLaunch` seam exposing `&Arc<TileSpec>` specs and an explicit `unsafe fn launch` ABI contract), and `PreparedComposeLaunch<P>` (all 8 compose kernels with explicit `unsafe fn launch`, `launch_with_rows`, and `launch_dynamic` ABI contracts).
  - Each prepared launcher prepares problem/tile geometry and compiles via `client.prepare_kernel(...)` once, then rebinds fresh buffer handles, varying runtime computation scalars, dynamic rows/extents (enforcing both `max_cube_count.0` and `max_cube_count.1` 2D grid limits, `static_sizes` immutability, vector `lane_count` divisibility, and `HeldRow` `exact_multiple` / capacity bounds), byte-span checks on stored buffers, and workspace capacity checks per launch.
  - Verified with `cubecl-ir` (5/5), `cubecl-runtime` (17/17), `cubecl-core` (5/5), `cubecl-cuda --features cpp --test prepared_kernel` (7/7), `cubek-reduce --features cubecl/cuda,cubecl/cuda-cpp --test prepared_launch` (7/7), `rustfmt --edition 2024 --check`, and `cargo clippy -- -D warnings` across all modified CubeCL, CubeK, and bridge crates.

## Rust bridge prepared handles & Python integration (`warm-runtime-dispatch`, Group 5, bead `17v`)

- **`cubecl_torch/native/bridge/src/{lib,composed,fused,fusion}.rs`:**
  - Added bounded per-device `PreparedTable` (`MAX_PREPARED_HANDLES = 1024`, monotonic non-reused `u64` IDs, `RwLock<HashMap<u64, Arc<PreparedEntry>>>` + FIFO `Mutex<VecDeque<u64>>`, consistent `order -> entries` lock ordering, dropping evicted `Arc`s outside locks so active launches and captured graphs keep their executable alive).
  - Separated immutable `ComposedSemantic` (cached per `(desc_str, has_outer_rows)`, holding pre-serialized `Arc<str>` stage ops and `index_scalar_slots`) from O(rank) layout rebinding (`ComposedBody::from_semantic_parts`) and physical preparation (`ComposedPhysicalCache`, cap `256`, keyed by exact `(blueprint, program_spec, active_elems, num_scalars, has_outer_rows, reduced_extent, fp, narrow_mask)` and consulted strictly *after* CubeK's `select_by_rule` + `try_prepare_problem` on non-static launches).
  - Wrapped `RecordedReadArg.replay`, `RecordedWriteArg.replay`, and `RecordedProgramArg.spec` in `Arc` for O(1) warm cloning, upgraded `Bridged.handles` to `RwLock` with a single-pass read-lock fast path, and enforced complete per-launch ABI parity (`declared_elems`, `min_buffer_lens`, `required_buf_aligns`, `has_outer_rows`, `reduced_extent`, `static_sizes`, live `compute_stage_vec_widths` when rows or any index scalar changes while skipping it in O(1) for ordinary operand scalar changes).
  - Added C FFI entry points `bridge_composed_reduce_select`, `bridge_prepare_reduce`, `bridge_prepare_fused_reduce`, `bridge_prepare_composed_reduce`, `bridge_launch_prepared` (resolving `handle_id` strictly before any stream/allocator work and returning `BRIDGE_ERR_STALE_HANDLE = 2` strictly pre-enqueue), `bridge_release_prepared`, and `bridge_prepared_count`.
- **`cubecl_torch/runtime/bridge.py` & `cubecl_torch/inductor/bridged.py`:**
  - Wired `_PreparedHandleCache` (bounded insertion-ordered `dict`, cap 256, lock-free snapshot reads, FIFO eviction/supersede release outside lock) into `BridgedKernel`, `FusedKernel`, and `ComposedKernel`, keyed by complete 5-class `_ptr_align_tuple`, `_narrow_mask`, and canonical geometry/legality scalars (excluding ordinary operand scalars), with a single transparent retry strictly on `STALE_HANDLE_ERROR` (`code == 2`) and zero retry on post-enqueue `BridgeError` (`code == 1`).
  - Replaced unseen-dynamic `composed_reduce_candidates` enumeration on the live `ComposedKernel` path with fast `_composed_reduce_select_cached` while keeping Python's `legality.cubek_qualification_reason` check.
- **Gate 2B verification (RTX 3080, `cubecl_torch/testing/results/warm-dispatch-gate2b.json`):**
  - Raw FFI: `bridge_composed_reduce_launch_dynamic_prepared` **18.82 µs** (vs **70.49 µs** baseline = **3.75×**, vs **31.43 µs** unprepared = **1.67×**; faster than `triton_jit_ln` **24.95 µs**, within ~3.8 µs of Triton's lowest-level C launcher `triton_compiled_ln` **15.00 µs**); `bridge_reduce_launch_dynamic_prepared` **21.18 µs** (vs **42.33 µs** baseline / **51.12 µs** unprepared, matching `triton_jit_row_sum` **20.81 µs**; `triton_compiled_row_sum` **10.27 µs**).
  - Unseen dynamic (`--profile-unseen`, 64 shapes): `ck_bridge_candidates_ffi` (**559.6 µs** at Gate 2A) replaced by `ck_bridge_select_ffi` (**32.3 µs**) + `ck_prepare_ffi` (**26.8 µs**); `ck_total` **864.8 → 227.6 µs** (**3.80×**), `rust_direct_unseen_cubek_rule_no_enum` **387.0 → 78.6 µs** (**4.92×**).
  - `nsys cuda_api_sum`: **0** `cuFuncSetAttribute` and **0** per-launch `cudaMemcpy` calls; `cuLaunchKernel` median **12.8 µs** + `cuCtxSetCurrent` **0.96 µs**.
  - Verified with `cargo test --manifest-path cubecl_torch/native/bridge/Cargo.toml --lib prepared_tests` (4/4), `PYTHON_GIL=0 pytest -q cubecl_torch/testing/test_prepared_bridge.py` (10/10), targeted regression suite (79/79), `ruff format/check`, `rustfmt --edition 2024 --check`, and `cargo clippy -- -D warnings`.
- **Group 5 Hydrogen review fixes (`90a532f63`) & Group 6 final qualification (`warm-dispatch-results.json`, `warm-dispatch.md`):**
  - Fixed free-threaded concurrent cold-miss race via `_PreparedHandleCache.put_if_absent` (atomic publish-or-reuse, releasing losing duplicate outside lock) and added Rust-side `BufferSpanExpr` / `min_buffer_lens` span verification to `PreparedComposedReduce` (O(nbufs) integer check on the hot path, dynamic re-evaluation on changed rows/index scalars).
  - Clarified stale-handle contract: `BRIDGE_ERR_STALE_HANDLE` guarantees zero reduction kernel submission (safe to retry against duplicate computation), while Python may have already allocated/zeroed a throwaway internal workspace tensor when `req_ws=True` (`HypercubeLastArrival`). Portability note: per-device monotonic `u64` handle IDs are device-scoped — preserve `(runtime, device, handle_id)` identity when generalizing the bridge beyond CUDA.
  - Final dual-GPU qualification: RTX 3080 `stage5_launch_add` **8.90 µs** (vs `triton_compiled_add` 10.21 µs), `bridge_composed_reduce_launch_dynamic_prepared` **18.69 µs** (3.77× vs baseline 70.49 µs), `ln_welford_f32_dynamic_unseen` E2E **466.7 µs** (3.85× vs 1797.6 µs); RTX 3090 `bridge_composed_reduce_launch_static_prepared` **20.52 µs** (2.94×), `ln_welford_f32_dynamic_repeated` E2E **199.3 µs** (2.34×); 7 `host_overhead.kernels()` 1.24×–1.84× faster; matched `optimizer` scoreboard **65.54 ms** (0.99× Triton's 66.51 ms, GIL off, no CUDA graphs, output rel L2 `3.10e-6`); controlled `PYTHON_GIL=0` vs `PYTHON_GIL=1` + `cProfile` established that free-threading is only 0–13% of E2E while the remaining ~70–85 µs E2E gap vs Inductor+Triton comes from Python `AutotunedKernel` + unified `_validate_core` contract validation (~100 Python calls/launch) vs Triton's direct C launcher.
  - All gates green: 336-case `manifest_check` **PASS** (0 diffs), full `pytest -q -n 4` **662 passed / 7 skipped / 0 failed**, `ruff` + `cargo fmt` + `cargo clippy -- -D warnings` clean across all modified crates, and fresh full-diff Hydrogen high code review (**0 blocking issues**).
  - **Subtree sync (2026-12-13, post-archive of `2026-12-13-warm-runtime-dispatch`):**
    - `sources/cubecl` (upstream `51e73bf4b9d12ac0c468a9d4b666e861c331c4b9`) → `Enferlain/cubecl` `main` @ `8baa632b1ee3c00792ba33b5b5aa9aa26a34331f`
    - `sources/cubek` (upstream `dcda23c633053eb21f074c1935eab3eaa6a0d549`) → `Enferlain/cubek` `main` @ `395ea11edfdd2d5a49fa8392ab94ddf362afe8a6`

## Transcendental float math IR operations (`transcendental-float-math`, Group 1, bead `4x9.3`)

- **`sources/cubecl` (`cubecl-ir`, `cubecl-cpp`, `cubecl-llvm`, `cubecl-wgpu`, `cubecl-spirv`):**
  - Added six backend-independent unary float IR ops to `crates/cubecl-ir/src/dialect/math.rs`: `Exp2PreciseOp` (`math.exp2_precise`, subnormal-preserving IEEE-class `2^x`, leaving existing approximate `Exp2Op` / `ex2.approx.ftz.f32` untouched for `cubecl-tile` softmax), `Log2Op` (`math.log2`), `Log10Op` (`math.log10`), `ErfcOp` (`math.erfc`), `ErfinvOp` (`math.erfinv`), and `LgammaOp` (`math.lgamma`).
  - Audited `const_eval!` across signed zeros, subnormals, infinities, NaNs, and domain boundaries: added `const_eval!` for `Exp2PreciseOp`, `Log2Op`, and `Log10Op`; left `ErfcOp`, `ErfinvOp`, and `LgammaOp` unfolded (matching `ErfOp`) so compile-time constants evaluate via target libm.
  - Per-target lowering vs explicit refusal matrix:
    - **CUDA & HIP (`cubecl-cpp`):** native `exp2`, `log2`, `log10`, `erfc`, `erfinv`, `lgamma` with `no_half` (`cuda_op_with_out!` + `hip_op_with_out!` for the four non-MSL ops; `function!(..., no_half)` for `Log2Op`/`Log10Op`).
    - **Metal (`cubecl-cpp`):** native `log2` and `log10`; `Exp2PreciseOp`, `ErfcOp`, `ErfinvOp`, and `LgammaOp` cleanly return `Err(CompileError::UnsupportedOp)` rather than emitting degraded approximations.
    - **LLVM (`cubecl-llvm`):** `Exp2PreciseOp => llvm.exp2`, `Log2Op => llvm.log2`, `Log10Op => llvm.log10` (matching existing NVPTX `libdevice.rs` and AMDGPU `ocml.rs` tables); `ErfcOp`, `ErfinvOp`, and `LgammaOp` explicitly declined.
    - **WGSL (`cubecl-wgpu`) & SPIR-V (`cubecl-spirv`):** native `Log2Op` (`log2` / `gl::Log2Op`); `Exp2PreciseOp`, `Log10Op`, `ErfcOp`, `ErfinvOp`, and `LgammaOp` explicitly declined rather than silently aliasing to FTZ `exp2`, inaccurate `log2 * log10(2)`, or catastrophic-cancellation `1 - erf`. Also moved WGSL emission into `WgslCompiler::compile_shader` with `EmissionErrors` (mirroring `cubecl-cpp`) so unsupported ops return `Err(CompilationError::Validation)` instead of panicking in `ComputeShader::Display`.
    - *Qualification boundary:* Only CUDA 13.0 (`cubecl-cpp` `Target::Cuda`) is numerically hardware-qualified by `4x9.3`. Non-CUDA lowerings (HIP, Metal `log2`/`log10`, LLVM `llvm.exp2`/`log2`/`log10` where both `Exp2Op` and `Exp2PreciseOp` map to `llvm.exp2` without verified subnormal preservation, WGSL `log2` where the WGSL spec permits subnormal FTZ, and SPIR-V `gl::Log2Op`) are implemented backend lowerings that remain **hardware-unqualified** until tested on those targets.
- **Final qualification & subtree sync (2026-12-15, post-archive of `2026-12-15-transcendental-float-math`):**
  - End-to-end backend qualification (`cubecl_torch/testing/results/transcendental-float-math.{md,json}`): 24/24 transcendentals admitted across pointwise/fused/composed CubeK paths, 69/69 0-bit-diff CUDA eager parity, dual-GPU RTX 3080/3090 timing qualified, 10-workload inventory eliminated all transcendental rejections (`27 -> 0`, CubeCL regions `14 -> 19`), and strict MOSS Image forward/backward passed (`cubecl 1 / rejected 0 / graph_breaks 0`, 58 CubeCL calls, `155.3 ms` = `0.90x` eager / `1.05x` Triton, GIL off, output rel L2 `0.00566`, 0 non-finite gradients) after resolving strided-view output disjointness (`g8b`) and store-to-footprint confinement.
  - `sources/cubecl` (upstream `51e73bf4b9d12ac0c468a9d4b666e861c331c4b9`) → `Enferlain/cubecl` `main` @ `91839276dffde50260f9ee0fe272d12b57998ed7` (`sources/cubek` unchanged @ `395ea11edfdd2d5a49fa8392ab94ddf362afe8a6`).

## Lockstep upstream sync (`cubecl` `831ada82c` / `cubek` `c43230fd4`, 2026-12-15)

- **`sources/cubecl` (`51e73bf4` → `831ada82cdb14650934fccc1e68db8edf2fe51e3`, 129 upstream commits):**
  - Adopted upstream `#2498` (segment-level `PointerLiveness`, root merging in stack moves, pre-move `mem2reg`), `#2502` (`DropBump` arena leak fix), `#2420` (dedicated per-stream `InfoMemory`), `#2440` (declaration-order `SharedLiveness::allocations: IMap`, dropping our local `.declared` patch), `#2409` (native `ldexp`), `#2413` (modular `cubecl-runtime/src/client/`), and `cubecl-server/src/stream/` split (`pool.rs`, `event/{multi_stream,aligner}.rs`).
  - Rebased local patches cleanly: `StreamPool::bind` / `try_slot_of` / `MultiStream::bind` + unbound `StreamId::is_bound()` error guard in `Aligner::align`; `Launcher::prepare` / `launch_prepared` and `Client::{bind_stream_with,register_external,unregister_external,set_compilation_observer}`; `CudaServer::stage_info_resource` combining `#2420` `InfoMemory` (backed by caller allocator on bound streams) with `WordWriter` upload on misses and fresh `command.empty` + `WordWriter` bypass under PyTorch CUDA graph capture (`owner_capturing`); `Welford<E, N>` in `cubecl-tile`; and all six `4x9.3` transcendental IR ops.
- **`sources/cubek` (`dcda23c6` → `c43230fd4c5c403abba0780217c51d25dfe1d21c`, 88 upstream commits) & `cubecl_torch/native/bridge`:**
  - Ported `cubek-microkernel/src/reduce` pairwise/strided/plane-0-shuffle optimizations onto `#1414`'s unified microkernel facades (evaluating `N::value()` outside `comptime!(...)` for `row_lanes`).
  - Ported `cubek-reduce` `DestinationLaunch` (`ReduceBinder::{bind_unbound_out,bind_unbound_io}`, `StoredTileDestination`, `dispatch_to`), `compose/`, `prepared_launch.rs`, `select.rs` (`plane_keeps_up`, `MIN_HYPERCUBE_EXTENT = 32_768`, `preferred_cube_staged`, `select_candidate_name`), and `cubecl_torch/native/bridge` (`Unbound::vector_value_count`, fallible `ReduceTensors::new`, `ReduceOutputMode::Single`) onto `#1397` / `#1407`'s flattened `cubek-reduce` API.
- **Verification & fork sync:**
  - Hydrogen code review (`d8457840`): **PASS — 0 blocking findings**.
  - Rust suites: `cubecl-cuda` (`bound_streams` 3/3, `fp_compilation` 1/1, `prepared_kernel` 7/7), `cubecl-cpp` (43/43), `cubecl-ir` (80/80), `cubecl-stage0` (18 + 13), `cubecl-torch-bridge` (17/17); `cargo clippy --all-targets -- -D warnings` clean.
  - Python & GPU gates: full `pytest -q -n 4 cubecl_torch/testing` **739 passed, 7 skipped, 0 failed** (after updating `test_bridge_allocations_are_pytorchs` to bind a fresh stream so `#2420` `InfoMemory` page allocation is observed, and reading `stage1_pytorch.patch` from `testing/data/`); 336-case `manifest_check` had 0 errors / 0 plan changes / byte-identical pointwise PTX, re-recorded and verified `PASS`; RTX 3080 warm-dispatch `bridge_composed_reduce_launch_dynamic_prepared` **19.34 µs** median (**18.18 µs** min); strict MOSS Image forward/backward **PASS** (`cubecl 1`, 0 rejected, 0 graph breaks, GIL off, output rel err `0.00566`, max grad-norm rel err `0.000939`, generated CubeCL kernel time improved **9.7 ms → 8.8 ms** across 58 calls).
  - Fork sync:
    - `sources/cubecl` (upstream `831ada82cdb14650934fccc1e68db8edf2fe51e3`) → `Enferlain/cubecl` `main` @ `5f8a43bafcfa47489072a8820f1247343df2827d`
    - `sources/cubek` (upstream `c43230fd4c5c403abba0780217c51d25dfe1d21c`) → `Enferlain/cubek` `main` @ `11900493fcf7c7923f60ae605725b9842ee356ec`

## Explicit FP8 conversion policy IR & portable software lowering (`fp8-storage`, Group 1, bead `4x9.11.2`)

- **`sources/cubecl` (`cubecl-ir`, `cubecl-opt`, `cubecl-core`, `cubecl-cpp`):**
  - Added `FloatOverflowPolicy` (`SaturateFinite`, `OverflowToInf`, `DecodePreserve`), `FloatOverflowPolicyAttr` (`cube.float_overflow`), and `E5M2_OVERFLOW_TO_INF_THRESHOLD_BITS` (`0x4770_0000` = `61440.0`) in `crates/cubecl-ir/src/types/fp8.rs` and `dialect/general.rs`.
  - Added bit-faithful `Fp8Format::encode_f32_bits` / `Fp8Format::decode_bits_to_f32` (preserving signed zero, `±inf`, and signed canonical quiet NaN `0x7fc0_0000 | (sign << 31)` instead of `float8-0.7.0`'s sign-stripping `to_f32()`; note `Fp8Format::E5M2.nan_code() == 0x7e`, `0xfe` for `-NaN`), `FloatAttr::from_fp8_bits` / `FloatAttr::from_f32_bits` (`attributes/mod.rs`), `"-NaN"` printing in `apfloat.rs::disp_value` so negative NaN constants round-trip through IR text, and made `f64_to_f32_round_to_odd` public (`value.rs`).
  - Added dedicated fail-closed `FpCastOp` (`cube.fp_cast`) with custom `Verify` enforcing the complete `(src, dst, policy)` matrix (guarding `IntegerType` widths outside `{8, 16, 32, 64}` before calling `ScalarType::elem_type`, and rejecting `F64` sources/targets, `UE8M0`, same-format casts, `(E4M3, OverflowToInf)`, encode with `DecodePreserve`, decode with `SaturateFinite`/`OverflowToInf`, non-FP8 pairs, and vector-size mismatches), policy-aware `ConstFoldInterface` (declining wide integer sources `I32/I64/U32/U64`, FP8 NaN decodes to `F32` because C++ `format_const` emits sign-erasing `(0.0f/0.0f)`, and target-dependent currently Ampere-qualified `F16`/`BF16` NaN widening/narrowing under bead `ddu`), `TriviallyUnrollable`, `Pure`, `CanMaterialize`, `PropagatesUniformity`, and `unrolling!(FpCastOp)` in `cubecl-cpp/src/shared/unary.rs`. `DecodePreserve` decodes FP8 to an `f32` intermediate preserving `±inf` and delegates non-`f32` destinations (`f16`, `bf16`, integers, `bool`) to ordinary `CastOp` semantics, keeping framework-specific exceptional integer conversion policies separate. Existing `CastOp` behavior is completely unchanged.
  - Extended `sources/cubecl/crates/cubecl-core/src/post_processing/minifloat.rs`: added `f32_to_fp8_bits_with_policy` (keeping the 2-arg `f32_to_fp8_bits` wrapper delegating to `SaturateFinite` for upstream `cubek-quant` / `cubecl-tile` callers), added the `is_subnormal` `select_many` guard before `magnitude * subnormal_scale` so `Vector::<u32, N>::cast_from(steps)` never sees out-of-range/non-finite values, added the `E5M2` `OverflowToInf` branch (`magnitude_bits >= 0x4770_0000 -> 0x7c`), and extended `LowerMinifloatCast` to lower every `FpCastOp` through `Fp8Container::Bytes` (even when `native == EnumSet::all()`) — folding constant-input `FpCastOp` encodes via `ConstFoldInterface` before lowering so `+NaN` constants preserve `0x7f`/`0x7e` instead of going through CUDA `(0.0f/0.0f)` (`-qNaN`) — without modifying `cubecl-cuda/src/runtime.rs` `emulated_conversion` registrations (deferred to `uaj.1`).
  - *Platform & compatibility note:* The subnormal safety guard adds one `select_many` in the shared software codec used by HIP/Metal/wgpu/software `CastOp` and `cubek-quant` while preserving bit-identical observable semantics; legacy CUDA `CastOp` still emits `__nv_cvt_float_to_fp8(input, __NV_SATFINITE, __NV_E5M2)`. Hardware qualification for Group 1 covers CUDA (`cubek-quant` `quant::fp8::` 9/9 passed); native `sm_89+` FP8 hardware conversion remains deferred (`uaj.3`).

## Dtype reduction performance fixes (`zoj` & `4wn`, 2026-12-18)

- **`sources/cubek` (`crates/cubek-reduce/src/{kernels,compose}/select.rs`, `tests/compose.rs`):**
  - Sized contiguous-row `preferred_cube_staged` plane counts from vectorized line count `lines = ceil(extent / lane_count)` relative to `lanes = hw.plane_dim()` (`>= 64 * lanes -> 16`, capped at `8` for `f64`; `>= 16 * lanes -> 8`; else `4`) instead of raw `extent >= 2048`, preserving `planes = 16` for all Stage 3 `f32` accuracy-band rows (`lines >= 2048`) and strided column reductions (`lines_along == BATCH`) while cutting `int8_sum (1024x4096)` from `10.35 -> 6.13 µs` on RTX 3080 (`0.71×` Triton) and `8.87 -> 6.31 µs` on RTX 3090 (`0.88×` Triton).
  - Updated contiguous `f64` reduction selection in both `kernels/select.rs` (`plane_keeps_up` + `filling_plane_shuffle` preferring `plane_count = 1`) and `compose/select.rs` (1-warp `PlaneHeld`/`PlaneStreaming` for filling single-pass outer-only `f64` reductions, and smallest filling `CubeHeld`/`CubeStreaming` plane count in `[2, 4, 8, 16]` for multi-stage `f64` reductions, preserving wider planes on few-row shapes and leaving non-`f64` composed selection untouched).
- **`sources/cubecl` (`crates/cubecl-cpp/src/shared/binary.rs`):**
  - Lowered CUDA `double` `FMinNanOp`/`FMaxNanOp` directly via integer-pipe `__double_as_longlong` NaN bit checks plus `fmin`/`fmax` instead of `polyfills::expand_{min,max}_nan` (which emitted two 1/64-rate FP64 `DSETP.NANU` compares per element), preserving bit-exact IEEE-754 `lhs`-first NaN payload propagation and CUDA signed-zero semantics (`f64_amax (2048, 1024)` dropped from `85.56 -> 31.62 µs` / `0.66×` Triton on RTX 3080 and `71.13 -> 26.20 µs` / `0.69×` Triton on RTX 3090).
  - *Platform counterparts:* HIP/Metal/wgpu/SPIR-V/LLVM keep their existing `FMinNanOp`/`FMaxNanOp` lowerings unchanged.

## Upstream sync (`cubecl` `77de845e0` / `cubek` `c11c732d5`, 2026-12-22)

- **Revision compatibility:** Selected upstream **`cubecl` `main` (`77de845e04296b99bc6f560c10af8095b5bdd02e`, `0.12.0-pre.4`, +47 commits)** with **`cubek` `main` (`c11c732d5b85884b8183196c86f70532f8a06df0`, `0.4.0-pre.4`, +51 commits)**. Although `cubek`'s `Cargo.toml` pinned `cubecl` at `7a2b1c1e0` (7 commits earlier), all 7 subsequent CubeCL commits (including `#2588` process-wide compilation server) are internal to `cubecl-server` and runtime crates with zero API breaks against `cubek`, verified end-to-end across all CubeCL, CubeK, bridge, and PyTorch suites.
- **Semantic overlap audit & resolutions:**
  - **Streaming loads (`cubecl#2551`):** Merged upstream binding-level `ATTR_STREAMING_BINDING` (`streaming_load_bytes` -> `cubecl_ldcs_{bytes}`) with our per-op `LoadOp::is_streaming`/`is_retained` (`ld.global.nc.L1::evict_first` / `ld.global.L1::evict_last`) in one `cuda_op_with_out!(LoadOp, ...)` in `cubecl-cpp/src/cuda/unary.rs` (per-op hints take precedence; binding-level streaming applies otherwise). Added `shared_readonly_tensors: Vec::new()` to `KernelLauncher::new_prepared`.
  - **Remainder lowering (`cubecl#2523`):** Upstream fixed `f32` `FModFloorOp` via exact `fmod` + bit-level opposite-sign adjust (`float_mod_floor`) and GPU LLVM `f32` `FRemOp` via integer significand reduction (`f32_remainder`). Our CUDA `FRemOp` (`fmod`) and `f64` remainder paths are unchanged (upstream left `f64` `FModFloorOp` on `x - floor(x/y)*y`), and `cubecl-llvm` `redirect_frem` still handles `f64` `frem`. Updated `test_contracts_fp.py` `floor_*` / `loaded_floor` audit references from the old broken `x - floor(x/y)*y` formula to `torch.remainder` (0 value and 0 signed-zero mismatches across all 257 IEEE edge-case pairs, including `1e10 % 3.0 == 1`).
  - **Packed `f16x2 <-> bf16x2` casts (`cubecl#2551`):** Verified CUDA emits `__float22bfloat162_rn(__half22float2(x))` / `__float22half2_rn(__bfloat1622float2(x))` (exact RTNE through `float2`, leaving `FpCastOp` and FP8 codecs untouched).
  - **Compilation server & `DeferredServer` (`cubecl#2525`, `#2574`, `#2588`):** `CudaServer` is now `DeferredServer<CudaComputeServer>`. Forwarded our 6 custom `Server` methods in `DeferredServer` (`bind_stream_with`, `register_external`, `unregister_external` / `set_compilation_observer` / `launch_prepared` calling `resolve_pending()` first, `prepare_kernel` compiling eagerly), disabled deferral for caller-owned bound streams (`!stream_id.is_bound()` in `LaunchDeferrer::may_defer`) so launches on PyTorch's `CUstream` always enqueue before returning, added `SelectedDeviceHandle::try_get` without fixing unset transports, adapted `CudaArtifactCompiler` to `SmArch` + `Arc<RetainedContext>` + `Self::reusable_source(&lowered)`, kept lazy `connect_element` on CUDA/HIP, and set `keep_ir: true` in `cubecl_torch/native/src/{cli.rs,bin/fp_probe.rs}` for `#2535`.
  - **Workspace management (`cubek#1436`, `#1466`):** Adopted upstream `ReduceCandidate::takes_workspace()` in `cubecl_torch/native/bridge/src/lib.rs` (dropping our duplicate `ReduceCandidate::requires_workspace()`), populated `arrivals_start_bytes: 0` in `prepared_launch.rs` (inheriting `#1436`'s 4-byte arrival alignment check and multi-layout `bytes_for` bound), adopted `GlobalStream::new` in `compose/candidate.rs`, and updated `tests/prepared_launch.rs` to current `ReduceTensors` / `Unbound::vector_value_count` / `takes_workspace` APIs.
  - **Physical-selection test alignment (`zoj`):** Updated `test_cubek_bridged.py::test_dynamic_shape_cubek_rule_resolves_per_shape_without_cache_aliasing` `planes=8` probe shape from `(64, 64)` to `(64, 2048)` to match `zoj`'s line-based `CubeStaged` sizing (`lines >= 16 * lanes = 512`).
- **Verification:**
  - `native_matrix` (old `831ada82c` vs new `77de845e0`): **244/244 identical** (`165 byte-identical, 79 rejected identically, 0 problems`).
  - Structural manifest (`manifest_check check --jobs 6`): **336/336 PASS (0 diffs)**.
  - Rust suites & cross-backend checks: `cubecl-stage0` **40/40**, `cubecl-torch-bridge` **18/18** (GPU), `cubecl-cpp` **45/45**, `cubecl-ir` **74/74**, `cubecl-server` **646/646**, `cubecl-cuda` (`bound_streams` **3/3**, `fp_compilation` **1/1**, `prepared_kernel` **7/7**), `cubek-reduce` (`compose` **16/16**, `prepared_launch` **7/7**), `cubek-quant` `quant::fp8::` **9/9**; `cubecl-wgpu` and `cubecl-cpu` compile cleanly; `cargo clippy --all-targets --locked -- -D warnings` clean across `native` (default, `llvm`, `hip-probe`) and `bridge`.
  - Python & GPU suites: full `pytest -q -n 4 cubecl_torch/testing` **801 passed, 16 skipped, 0 failed** + `CUBECL_TORCH_SLOW=1 -k rust_suite` **1 passed** (covering `cubecl-llvm` FP rewrites).
  - Targeted RTX 3080 paired timings (3 alternating rounds vs Triton): `int8_sum_rows` **6.65 vs 8.57 µs (`0.776×`)**, `f64_sum` **27.87 vs 27.97 µs (`0.996×`)**, `f64_amax` **31.45 vs 47.76 µs (`0.659×`)**, `f64_var_mean` **54.61 vs 58.73 µs (`0.930×`)**, `f64_layer_norm` **79.76 vs 90.61 µs (`0.880×`)**, `f64_softmax` **322.95 vs 327.15 µs (`0.987×`)** — all `zoj`/`4wn` gains preserved.
  - Strict MOSS Image forward/backward (RTX 3090, GIL naturally off on 3.14t): **PASS** (`cubecl 1`, 0 rejected, 0 graph breaks, step **107.8 ms** = `0.82×` eager `131.7 ms`, 58 CubeCL calls / `10.1 ms`, peak `4.1 GiB`, output rel err `0.00566`, max grad-norm rel err `0.000939`).
- **Fork sync:**
  - `sources/cubecl` (upstream `77de845e04296b99bc6f560c10af8095b5bdd02e`) → `Enferlain/cubecl` `main` @ `2dcb3eed95c5fa8cf599663af3a94b3d78adb2b4`
  - `sources/cubek` (upstream `c11c732d5b85884b8183196c86f70532f8a06df0`) → `Enferlain/cubek` `main` @ `1edeb1973bf94c8d434f37884cdf775a40d1c94d`

## Reduction combiners algebra & composed primitives (`reduction-combiners-coverage` Checkpoint 1, beads `4x9.18`/`4x9.9`/`4x9.8`)

- **`sources/cubecl` (`cubecl-cpp`, `cubecl-tile`):**
  - Promoted sub-word integers (`i8`/`i16`/`u8`/`u16`) through 32-bit CUDA/HIP shuffle instructions by adding `promotes_int!` (`IntPromotedOp`) to `BroadcastOp`, `ShuffleOp`, `ShuffleXorOp`, `ShuffleUpOp`, and `ShuffleDownOp` in `crates/cubecl-cpp/src/shared/plane.rs` (47/47 `cubecl-cpp` tests pass across CUDA and HIP).
  - Established UB-free two's-complement modular integer arithmetic in `crates/cubecl-tile/src/algebra/carrier.rs`: added `wrapping_add`/`wrapping_mul` (reinterpreting signed `i8`/`i16`/`i32`/`i64` scalars/vectors through same-width unsigned `ReinterpretCastOp`, performing `IAddOp`/`IMulOp`, and reinterpreting back) in `Carrier::combine`, and routed signed-integer `UnitShare::Plane` `Sum`/`Prod` through descending butterfly XOR (`across_plane_butterfly`) instead of `plane_sum`/`plane_prod`'s signed C++ `+`/`*` polyfills (leaving float and unsigned integer codegen untouched).
  - Added `Monoid::BitXor` (`identity = 0`, `BitwiseXorOp` intrinsic refusing float types, butterfly XOR plane reduction) across `cubecl-tile/src/algebra/{monoid,carrier}.rs`, `ops/reduce/leaf.rs`, `tile/init.rs`, and `tile/kind/memory/base.rs`.
  - Fixed `cubecl-tile/src/algebra/indexed.rs`: made `Indexed::wins` and `later_takes`/`combine_later` explicitly validity-aware (`index != u32::MAX` takes precedence over value comparisons so inactive/padded lanes can never win regardless of payload), replaced `Indexed::across_plane`'s split `Vector::across` + `plane_min` (which corrupted `[-0.0, +0.0]` to `(+0.0, 0)`) with descending butterfly XOR + leader `plane_broadcast` (and descending butterfly + leader `plane_shuffle` in `across_group`), and added `Indexed::{new,from_scalars,scalar_value,scalar_index,reduce_lanes}`.
- **`sources/cubek` (`cubek-microkernel`, `cubek-reduce`, `cubek-compose`):**
  - Added `ReduceOperation::BitXor` (`Monoid::BitXor`, `ReadMap::AsRead`, `ReduceCarrier::Values`, `edge_monoid() => Monoid::BitXor`, aligned with `cubek_std::algebra::Algebra::Monoid`) and updated exhaustive matches across `cubek-microkernel`, `cubek-reduce`, and `cubek-compose`.
  - Extended `cubek-microkernel::compose` (`traits.rs`, `held.rs`, `ownership.rs`) and `cubek-reduce::compose` (`candidate.rs`) for integer `Acc: Numeric`, exact `edge_monoid()` physical padding (`All` pads inactive slots with `1`, `Any` with `0`), and coupled validity-aware `ReduceItemKind::{ArgMax, ArgMin}` built on `cubecl::tile::Indexed<Acc, N>` with `reduced_indices: &Sequence<u32>` on `ComposeProgram::eval_outer`, conditional `Sequence<Shared<[u32]>>` slabs (zero extra shared memory or IR when `!spec.has_indexed()`), `reduced_extent < u32::MAX` validation, and `Indexed`/`i64` register & shared-memory accounting (keeping `f64` warp-width throttling scoped strictly to `f64`). Verified by 18/18 `cubek-reduce --test compose` and 7/7 `prepared_launch` CUDA GPU tests.
  - Updated `cubek-reduce/src/kernels/select.rs::preferred_cube_staged` for strided column reductions (`lines_along == BATCH`): pick `planes = 16` when `extent >= 256` and per-lane load width `lane_count * input.size() < 16` (e.g. `f32`/`bf16`/`i32` `ArgMax`/`ArgMin` capped to `lane_count = 2` by `i64` index output, raising RTX 3080 DRAM SOL from `48.2%` to `66.8%` and cutting `f32_argmax_cols (1024x2048)` from `25.49 -> 16.78 µs` vs Triton `18.12 µs` = `0.926×` on RTX 3080 and `26.03 -> 16.40 µs` vs `17.65 µs` = `0.929×` on RTX 3090), leaving 16B-loaded `sum`/`i64` reductions and short extents untouched.
  - Added shared `ReducePlanner::check_operation_accumulator` in `cubek-reduce/src/kernels/placement.rs` (reused by composed preparation in `compose/candidate.rs`) declining floating-point `BitXor` accumulators with `Decline::Unserved` before expansion, plus odd-only nonzero overflowing `Prod` fixtures (`cubecl-tile::algebra::carrier`, `cubek-reduce/tests/compose.rs`) and aggregate 8-topology coverage assertions (external review 1/5 `b4351fdae`).
  - Post-review audit of the sub-16B strided column rule (`lines_along == BATCH && extent >= 256 && lane_count * input.size() < 16 -> planes = 16`) verified all 16B-aligned and promoting `FUSED_REDUCE` integer cases remain on `planes = 8`, while all 10 changed non-indexed sub-16B cases (`f32`/`bf16`/`f16->f32`/`f64` at `extent = 1024` and `256`) improved by `1.28×–1.86×` on RTX 3080 and RTX 3090 with zero regressions.
- **Fork sync (`reduction-combiners-coverage` + post-review 1/5–5/5 closure, 2026-12-22):**
  - `sources/cubecl` (upstream `77de845e04296b99bc6f560c10af8095b5bdd02e`, tree `ac9ff306bdb0c26ac2f16edb8fd910b1e82a5e93`) → `Enferlain/cubecl` `main` @ `c60f17d510813db1596c37b8a87d6409d2c59d07`
  - `sources/cubek` (upstream `c11c732d5b85884b8183196c86f70532f8a06df0`, tree `1efcb9d497c30b23d75cfababf6228458b0247c8`) → `Enferlain/cubek` `main` @ `f69d1ce086fe41839982e91e3e50261bbf7efffb`

## Multi-axis composed reductions (`multi-dim-reductions`, bead `4z8.7`)

- **`sources/cubek` (`crates/cubek-reduce/src/compose/{problem,candidate}.rs`):**
  - Generalized `ComposeRoutineProblem` from a single `axis: usize` to ordered multi-axis `reduced_axes: Vec<usize>` via `ComposeRoutineProblem::stated_composed_axes` (keeping `stated_composed` as a single-axis wrapper). Enforces explicit constructor invariants (shape/stride rank agreement, non-empty unique in-range `reduced_axes`, checked `usize` outer/reduced extent products, and singleton-axis handling).
  - Separated `innermost_reduction_contiguous` (the innermost non-unit reduced axis has stride `1`, or all reduced axes are singletons — required by `compose/candidate.rs::prepare_setting`) from `whole_reduction_contiguous` (all non-unit reduced axes coalesce into one stride-1 run). Coalesces adjacent stride-contiguous active reduced axes before computing `ElemAlignment::new` with the innermost active segment placed last, so contiguous multi-axis reductions (`[H, W]` -> `H*W`) achieve full vector widths while non-contiguous multi-segment reductions (`[N, H*W]` with strides `[C*H*W, 1]`) cap `vector_size` strictly against inner-segment extents and every outer/segment stride.
- **Fork sync (`multi-dim-reductions`, 2026-12-27):**
  - `sources/cubek` (upstream `c11c732d5b85884b8183196c86f70532f8a06df0`, tree `66c538120f859a4d045ed701cbb27d572407c3cd`) → `Enferlain/cubek` `main` @ `88790066fa56d454dda7e4f0df8c6029d044216c` (`sources/cubecl` unchanged @ `c60f17d510813db1596c37b8a87d6409d2c59d07`).

## Global-space PTX `atomic_add` emission (`effects-mutation-scatter`, bead `4x9.12`)

- **`sources/cubecl` (`crates/cubecl-cpp/src/cuda/atomic.rs`):**
  - Extended the `atomic_add!` CUDA PTX emission macro to inspect the pointer operand's `AddressSpace`: when `PointerType::address_space` is `AddressSpace::Global(_)`, emits `{ .reg .u64 g; cvta.to.global.u64 g, %0; red.relaxed.gpu.global.add{ftz}{vec}.{ty} [g], %1; }` (or `atom.relaxed.gpu.global.add` when the result is read) instead of generic-space `red.relaxed.gpu.add` / `atom.relaxed.gpu.add`. Eliminates NVRTC/`ptxas` generic-pointer `ISSPACEP.SHARED` branching on every scalar global atomic add (`f32`, `f64`, `f16`, `bf16`, `i32`, `i64`), bringing 1M-element `scatter_add` to Triton parity or faster on RTX 3080 and RTX 3090 (`i32`: `0.968×` / `0.987×`, `f16`: `0.996×` / `0.886×`, `f64`: `1.015×` / `1.012×`, `f32`: `1.072×` / `1.129×`). Shared-memory and generic pointers keep their existing generic-space PTX lowering unchanged.
  - *Platform counterparts:* CUDA-specific PTX inline-assembly macro (`cuda/atomic.rs`); HIP/Metal/wgpu/LLVM atomic lowerings are untouched.
- **Fork sync (`effects-mutation-scatter`, 2026-12-28):**
  - `sources/cubecl` (upstream `77de845e04296b99bc6f560c10af8095b5bdd02e`) → `Enferlain/cubecl` `main` @ `532af52f495bb143ce312013cc34f0d75f27a0c7` (`sources/cubek` unchanged @ `88790066fa56d454dda7e4f0df8c6029d044216c`).


## Online softmax & `FMax` primitives (`online-softmax-reductions`, Checkpoint 1, bead `4x9.10`)

- **`sources/cubecl` (`cubecl-tile`):**
  - Added float-only `Monoid::FMax` (`algebra/{monoid,carrier}.rs`, `ops/reduce/leaf.rs`, `tile/init.rs`, `tile/kind/memory/base.rs`) combining via non-NaN-propagating `FMaxOp` (`max(a, b)` = CUDA `fmaxf`/`fmax`) and `plane_max` directly (without `plane_keeping_nan`), with **`NaN`** as its exact two-sided algebraic identity across accumulator initialization, ragged tail padding, plane reductions, and shared-memory merges (eliminating ragged all-`NaN` → `-inf` padding artifacts while preserving `-0.0` bit-exactness on `f32` and `f64`).
  - Added coupled `OnlineSoftmaxPair<E, N>` (`algebra/online_softmax.rs`, wired in `algebra/mod.rs` and exported from `lib.rs`) implementing the topology-invariant Inductor/Triton raw `(max, sum)` truth table: `identity() = (-inf, 0.0)`, `single(x) = (x, select(x == -inf, 1.0, 1.0 + (x - x)))`, `from_partial(m, s) = (m, select(m == -inf, s, s + (m - m)))`, vector-max amortized accumulation (`accumulate_vector` / `accumulate_partial_vector` using `N + 1` exponentials per vector and 2 scalar state registers), exact two-sided empty-identity `combine`, and two-phase single-exponential `reduce_lanes` and `across` (`Plane`/`Group`) with leader broadcast.
  - *Platform counterparts:* Portable CubeCL/CubeK IR (`FMaxOp`, `FMaxNanOp`, `ExpOp`, `SelectOp`, `Carrier::across`, `GroupReduce::Halving`) with zero CUDA-only PTX; compile-checked against `cubecl-wgpu` and `cubecl-cpu`, hardware-qualified on CUDA (`f32` and `f64` in `cubecl-tile` lib tests; `f16`/`bf16` widen through `f32` in Inductor reductions and are qualified end-to-end in Checkpoints 3–4).
- **`sources/cubek` (`cubek-microkernel`, `cubek-reduce`, `cubek-compose`):**
  - Added `ReduceOperation::FMax` (`Monoid::FMax`, `edge_monoid = Monoid::FMax`, `ReadMap::AsRead`, `ReduceCarrier::Values`, `testing/host.rs` `edge_identity`, `kernels/domain.rs` `indexed_operation` refusal, `Decline::Unserved` for non-float accumulators in `ReducePlanner::check_operation_accumulator`, mapped in `cubek-compose::prepare::reduce`).
  - Added `ReduceItemKind::{OnlineSoftmaxReduce, OnlineSoftmaxCombine}` (`input_arity = 1 | 2`, `accumulator_state_arity = 2`, `result_arity = 2`) across `cubek-microkernel::compose/{traits,held,ownership}.rs` (including `ComposeSpec::has_online_softmax` enforcement in `ComposeHeldShape::fits_streaming_registers`) and `cubek-reduce::compose/candidate.rs` with scalar vector-max accumulation across all 4 ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`), `HeldRow` + `Streaming`, `GroupReduce::{Shuffles, Halving}`, and prepared launches.
  - Verified with `cubecl-tile` GPU tests (`fmax_monoid_nan_identity_and_specials`, `online_softmax_pair_truth_table_agrees_across_all_paths` covering `f32` and `f64`), `cubek-microkernel` (93/93), `cubek-reduce` placement + `compose` (19/19, including `GroupReduce::Halving` for `FMax`/`OnlineSoftmaxReduce`/`OnlineSoftmaxCombine`, dirty partials, and negative preparation checks) + `prepared_launch` (7/7), `cubecl-wgpu`/`cubecl-cpu`/`cubek-compose` compile checks, `cargo fmt`/`clippy -- -D warnings`, and `cubecl_torch/native/build.sh`.
- **Fork sync (`online-softmax-reductions`, 2026-12-29):**
  - `sources/cubecl` (upstream `77de845e04296b99bc6f560c10af8095b5bdd02e`) → `Enferlain/cubecl` `main` @ `bffb333c1f7216acdcada6879c339ff9687b1a14`
  - `sources/cubek` (upstream `c11c732d5b85884b8183196c86f70532f8a06df0`) → `Enferlain/cubek` `main` @ `0d1bef2177d954ba3135121f89508c6ad895451b`

## Device-scoped ordered atomics, `cubek-scan`, and `cubek-sort` (`scan-sort-bucketize`, bead `4x9.13`)

- **`sources/cubecl` (`cubecl-ir`, `cubecl-core`, `cubecl-cpp`, `cubecl-cuda`, `cubecl-hip`, `cubecl-spirv`, `cubecl-llvm`):**
  - Added `ATTR_KEY_ATOMIC_ORDER` (`atomic_order`, `set_atomic_order` in `cubecl-ir/src/dialect/atomic.rs`), `Features::device_acquire_release_atomics` (set `arch_version >= 70` in `cubecl-cuda`, `backend != HipBackend::Llvm` in `cubecl-hip`, `false` on Metal/Vulkan/LLVM), and `Atomic::load_ordered(order, sync)` / `Atomic::store_ordered(value, order, sync)` in `cubecl-core/src/frontend/element/atomic.rs`.
  - Lowered 4-/8-byte ordered `AtomicLoadOp` / `AtomicStoreOp` in `cubecl-cpp/src/shared/atomic.rs` to CUDA PTX `ld.acquire.<cta|gpu|sys>.u{32,64}` / `st.release.<cta|gpu|sys>.u{32,64}` (with `: "memory"` clobber and lvalue-safe staging) and HIP `__hip_atomic_{load,store}` at `__HIP_MEMORY_SCOPE_<WORKGROUP|AGENT|SYSTEM>`, verified by `cubecl-cpp` CUDA+HIP unit tests (`shared::atomic::tests`).
  - Added explicit `atomic_order(...).is_none()` assertions in `cubecl-cpp/src/metal/atomic.rs`, `cubecl-spirv/src/ops/atomic.rs`, and `cubecl-llvm/src/shared/to_llvm/atomic.rs` so unsupported backends never silently degrade ordered atomics to relaxed.
- **`sources/cubek` (`crates/cubek-scan`, `crates/cubek-sort`):**
  - Created `cubek-scan`: deterministic zero-tuning `select_blueprint(hw, problem)`, `SingleCube` cooperative inclusive scan (`K in 1..=4` heterogeneous tuples, exact 4-level ordered prefix composition, contiguous-prefix warp scan without validity shuffles, bank-conflict-free coalesced shared-memory transpose, inter-tile reuse barriers), forward-progress-safe `SplitDecoupledLookback` (dynamic logical tile IDs `workspace[row].fetch_add(1u64)`, `Packed32` single-word & `Split64` device release/acquire 3-word status descriptors, 32-wide warp-parallel lookback fused into Barrier 2 with `sync_plane()`, in-place `tile_smem` local prefix), and deadlock-free 3-pass `MultiPass` fallback for targets where `supports_decoupled_lookback(hw)` is false.
  - Created `cubek-sort`: persistent cooperative `(value, index)` bitonic merge-sort parameterized by hardware `plane_dim` `W` and power-of-two blocked per-thread ownership `E = P / cube_dim_x` (`stride < E` register-local, `E <= stride < E * W` intra-plane `plane_shuffle_xor`, `stride >= E * W` warp-uniform half-active shared-memory exchange; rolled runtime `stage`/`stride` loops avoiding register spills; exact `triton_helpers.sort_with_index` comparator with valid-mask padding-to-end, NaN-highest, `stable` index tie-breaking, bitwise payload/`-0.0` preservation; shared-memory budget refusal up to `P = 16384`).
- **Fork sync (`scan-sort-bucketize`, 2026-12-30):**
  - `sources/cubecl` (upstream `77de845e04296b99bc6f560c10af8095b5bdd02e`) → `Enferlain/cubecl` `main` @ `6a1b45d440494763845b6a148a3a746c8e07fb33`
  - `sources/cubek` (upstream `c11c732d5b85884b8183196c86f70532f8a06df0`) → `Enferlain/cubek` `main` @ `067f0198e9a730c18e9c98a9e883fd82985ffe83` (includes `cubek-scan` workspace & blueprint launch validation hardening)

## Matched upstream sync (`cubecl` `56c1012c5` / `cubek` `89e86be8f`, 2026-12-30)

- **Revision compatibility:** Exact matched upstream pair — **`cubecl` `56c1012c571d1ffde8b9dbc95830aad55ef30b02`** (+23 commits) with **`cubek` `89e86be8f18d9db2a90cea2a36e1ac13fdb249e4`** (+34 commits, pinning `cubecl` at `56c1012c` in `cubek#1568`). Standalone integration change completed before `4x9.14` (matmul/convolution templates).
- **`sources/cubecl` audit & resolutions (9 overlapping files):**
  - **Device capability refactor (`cubecl#2605`):** Dropped local `device_acquire_release_atomics` patches from `cubecl-cuda/src/runtime.rs` and `cubecl-hip/src/runtime.rs` and relocated them into `cubecl-ir/src/devices/{cuda.rs::register_volta, hip.rs::register_cpp, llvm/support.rs::restrict_common}` with offline unit tests (also fixing latent CUDA+LLVM over-advertisement).
  - **CUDA graph capture page-refusal retry (`cubecl#2623`, `#2626`):** Updated `stage_info_resource` in `cubecl-cuda/src/compute/server.rs` from `stream.capturing.fail(...)` to `stream.capturing.refuse_page(err.clone())`. Verified `#2626`'s `GarbageCollector::pending` (`HashMap<usize, Arc<()>>`) and `HOST_WAIT_VOIDS_CAPTURE = false` on CUDA are fully compatible with `StreamPool::bind`, external memory, `CallerAllocator`, and `DeferredServer`.
  - **Checked indexing (`cubecl#2628`):** Verified descriptor compiler (`ExecutionMode::Unchecked`), `cubek-reduce` (`launch_unchecked`), and `cubek-scan` (`split_scan_decoupled_kernel` intrinsic GPU time on RTX 3080 measured **38.35 µs** vs 43.07 µs pre-upgrade — zero regression while preserving safe checked workspace bounds for direct callers).
  - **Retained intact:** All local bridge/runtime (`PreparedKernel`, bound streams, external memory, `words.rs`, `StaticSizes`, `prec_div`), FP hardening/`FpCastOp`/transcendentals, ordered atomics, global PTX `atomic_add`, and `cubecl-tile` algebra extensions (`Welford`, `OnlineSoftmaxPair`, `BitXor`, `FMax`, validity-aware `Indexed`).
- **`sources/cubek` `cubek-compose` audit & resolutions (`#1535`, `#1549`, `#1555`, `#1559`, `#1560`):**
  - **Superseded upstream (dropped):** Deleted local edits across `cubek-reduce/src/kernels/{routines/*, placement.rs, setting_launcher.rs}` (13 files) replaced by `cubek-compose`'s 4 canonical scope kernels (`{unit,plane,cube,hypercube}_composition_kernel`) and `cubek-compose/src/prepare/reduce.rs::plan_admission` (where `BitXor`/`FMax` accumulator checks were migrated alongside `digest_encoder.rs` non-colliding algebra tags `1001`/`1002`).
  - **Reused upstream infrastructure:** Adopted `StageCacheResolver` + `PreparedLaunch` structural planning, canonical scope kernels for `FUSED_REDUCE` (`execute_dispatch_to` / `execute_dispatch_unbound_to`), `HypercubeArrivalGate` (re-attaching our plane-0 single-value merge inside `merge_and_reset_last`), and `#1559` row-clamped hypercube splitting.
  - **Retained locally (exceeds upstream):**
    1. Multi-barrier composed-reduction stack (`cubek-microkernel/src/compose/*`, `cubek-reduce/src/compose/*`) — zero upstream overlap, preserving arbitrary recorded SSA, multi-barrier composition, heterogeneous accumulators, segmented vectorization, and numerical contracts.
    2. Compiled `PreparedKernel` execution fast path (`cubek-reduce/src/kernels/prepared_launch.rs`, rewritten cleanly onto the 4 canonical scope kernels with `PreparedTileDestination`). Upstream `PreparedLaunch` / `PreparedSink` is structural-only (verified: unprepared `bridge_reduce_launch_static`/`dynamic` ~39–41 µs on RTX 3080 vs compiled `PreparedReduceLaunch` ~21–22 µs, ~1.9× faster).
    3. Zero-tuning `select.rs` rules (`select_candidate_name`, `MIN_HYPERCUBE_EXTENT`, across-axis `unit_keeps_up`, `f64` `filling_plane_shuffle`, `preferred_cube_staged` 16/8/4 planes), microkernel reduce numerical/perf patches, `cubek-scan`, and `cubek-sort`.
    4. Zero source changes required in `cubecl_torch/native/bridge`.
- **Verification:**
  - `native_matrix` (pre-upgrade `77de845e` vs new `56c1012c`): **244/244 identical** (`165 byte-identical, 79 rejected identically, 0 problems`).
  - Structural manifest (`manifest_check check --jobs 6`): **326/336 byte-identical**; all 10 diffs were strictly `row_sum|first_use` `rejected` entries where `cubek#1559` clamped short rows to one hypercube part so `unit_lines=8/2` now deduplicate early as `"duplicate prepared kernel of hypercube-last-arrival-reduce planes=P unit_lines=32"` (zero artifact, plan, IR, CUDA, or PTX diffs). Audited all 10, updated `manifest.json`, and verified `manifest check: PASS`.
  - Rust tests & linters: `cubecl-ir` **158/158**, `cubecl-cpp` **PASS**, `cubecl-server` **647/647**, `cubecl-stage0` **45/45**, `cubek-compose` (`cpu`) **154/154**, `cubek-scan`/`cubek-sort` **PASS**; `cargo clippy -- -D warnings` clean across `native`, `bridge`, and `cubek-{compose,reduce,scan,sort}`; `ruff format --check . && ruff check .` clean.
  - Full Python/GPU suite: **921 passed, 0 failed, 16 skipped** (updated 2 entry-name assertions from `reduce_kernel` to `composition_kernel` in `test_cubek_bridged.py` and `test_bridge.py`; verified `test_prepared_bridge`, `test_cuda_graph_capture`, `test_scan`, `test_sort`, `test_bucketize`, `test_effects_mutation_scatter`, `test_online_softmax`, `test_composed_reduce_bridge`).
- **Fork sync (2026-12-30):**
  - `sources/cubecl` (upstream `56c1012c571d1ffde8b9dbc95830aad55ef30b02`) → `Enferlain/cubecl` `main` @ `a4096068a0cede4ddcbaf08bbaca9cef32f0b58d`
  - `sources/cubek` (upstream `89e86be8f18d9db2a90cea2a36e1ac13fdb249e4`) → `Enferlain/cubek` `main` @ `7f429a4a1aaa564fa3744277777208fd228b0ca8`

## Matmul & convolution templates ecosystem foundation (`matmul-conv-templates`, bead `4x9.14`)

- **`sources/cubecl` (`cubecl-runtime`, `cubecl-ir`, `cubecl-cuda`, `cubecl-tile`):**
  - **Zero-byte slice upload hang fix** (`cubecl-runtime/src/client.rs`): guarded `create_from_slice(&[])` so empty slice uploads never block waiting on an empty async transfer.
  - **Architecture-neutral SM occupancy attributes** (`cubecl-ir/src/properties.rs`, `cubecl-ir/src/devices/cuda.rs`, `cubecl-cuda/src/runtime.rs`): added optional `max_registers_per_sm`, `max_registers_per_cube`, `register_alloc_granularity`, `max_shared_memory_per_sm`, `max_cubes_per_sm`, and `max_units_per_sm` to `HardwareProperties` and populated them via CUDA Driver API queries + per-`SmArch` warp register allocation granularity.
  - **Capture-safe `StagedInfoGuard::Caller`** (`cubecl-cuda/src/compute/server.rs`): routed `stage_info_resource` through `CallerAllocator` during CUDA graph capture so info-buffer staging allocates from PyTorch's active capture pool rather than refusing capture.
  - **`TileTensorTemplate` handle rebinding & `Unbound::with_boundaries`** (`cubecl-tile/src/launch/arg/tensor.rs`, `cubecl-tile/src/launch/binding/bound.rs`): captured immutable `TileTensorLaunch` metadata (`Arc<TileSpec>`, shape/strides, alignment/span, streaming, `runtime_map`, TMA, scales/index/codebook) with checked `rebind_handle` validation, and added `Unbound::with_boundaries` mirroring `Bound::with_boundaries`.
- **`sources/cubek` (`cubek-compose`, `cubek-reduce`, `cubek-convolution`):**
  - **Resource-aware occupancy & wave-quantized `TimePredictor`** (`cubek-compose/src/select/predictor.rs`, `lib.rs`): separated physical legality from per-unit and per-cube/SM register spilling (with warp register allocation granularity), modeled SM residency limits (blocks, warps, registers, shared memory) and wave quantization (`ceil(cubes / (sm_count * resident_cubes_per_sm))`), and added `shortlist_indices` for top-K shortlist selection (qualified across all 59 candidates on RTX 3080/3090 plus held-out scoreboard geometries in `cubecl_torch/testing/results/matmul-conv-templates/analytical-selector-qualification.md`).
  - **Generalized `CompiledComposeLaunch<O, I>`** (`cubek-compose/src/launch/{compiled.rs, mod.rs}`, `cubek-reduce/src/kernels/prepared_launch.rs`): unified compiled `PreparedKernel` execution across all four canonical scope kernels (`Unit`, `Plane`, `Cube`, `Hypercube`) with `PreparedTileDestination`, pre-zeroed self-resetting `ArrivalCounters::into_arg()` (no per-launch `zero_counters` kernel), static `CubeCount`/`PartitioningArg` caching, and dynamic extent re-evaluation. Migrated `cubek-reduce/src/kernels/prepared_launch.rs` onto `CompiledComposeLaunch` with zero ABI or manifest regressions.
  - **`cubek-convolution` generic destinations & vectorized per-channel bias** (`cubek-compose/src/prepare/contract/windowed.rs`, `cubek-compose/src/routines/cube/kernel.rs`, `cubek-convolution/src/kernels/tiled/{prepared,preparer,candidate,binding,problem,mod}.rs`, `cubek-convolution/src/tensors/{operands,axes,base}.rs`):
    - Exposed `PreparedLaunch` on `CubeStagedConvPrepared` (`prepared_launch()`), `prepare_problem`/`prepare_problem_estimated`/`prepare_sink` on `CubeStagedConvPreparer` & `CubeStagedConvCandidate`, `ConvOutput::{Bound, Sink}`, `ConvTensors::{sink, forward_sink, problem, into_operands}`, `ConvProblem::from_geometries`, and `ConvSinkBinding`.
    - Enabled `supports_sink: specs.epilogue == ContractEpilogue::None && !specs.is_phased` in `windowed.rs::prepare_cube` and moved `served.tile()` inside `ContractEpilogue::BiasAdd` in `run_cube_staged_epilogue`.
    - Vectorized per-channel `ContractEpilogue::BiasAdd { dim }` along `inner_out == dimensions.n` when unphased (removing the `out_width = 1` scalar-store degradation; RTX 3080 `sdxl_l0_res` bias overhead dropped from ~2.5× to `1.15×` at `out_width = 8`, and `1.30×` on RTX 3090).
- **Fork sync (`matmul-conv-templates`, 2026-12-31):**
  - `sources/cubecl` (upstream `56c1012c571d1ffde8b9dbc95830aad55ef30b02`) → `Enferlain/cubecl` `main` @ `d41fe0b09528c5c7f5657b7941ff52dafc4eb910`
  - `sources/cubek` (upstream `89e86be8f18d9db2a90cea2a36e1ac13fdb249e4`) → `Enferlain/cubek` `main` @ `ad5c871180f33e4a0aa3b654e0e924125f51b599` (includes making `cubek-matmul/tests/analytical_selector_qualification.rs` opt-in via `#[ignore]` / `CUBECL_TORCH_PROBE_DIR` so standalone fork tests pass)

## Cross-architecture qualification fixes (Ada `sm_89` & Blackwell `sm_120`, 2026-12-31)

- **`sources/cubek` (`crates/cubek-reduce/src/kernels/select.rs`, bead `dnf`):**
  - Capped `hypercube_filling_the_device` to `unit_line_count <= 8` for floating-point (`f32`/`f16`/`bf16`) `Sum`, `Mean`, and `Prod`. On 188-SM Blackwell (`sm_120`), `256x32768` previously split into `hypercube-last-arrival-reduce planes=4 unit_lines=32`, creating long serial per-unit chains outside Triton's FP32 numerical band (`1.1130×`); capping at `unit_lines=8` restored exact parity (`0.9535×` on live Blackwell, `20/20` Stage 3 plain pass). Added a scoped 5-SM virtual hardware matrix (`58, 68, 132, 160, 188` SMs) in `kernels::select::tests`.
- **`sources/cubek` (`crates/cubek-scan/src/kernels.rs`, bead `arw`):**
  - Converted `split_scan_decoupled_kernel` lookback polling from per-lane divergent `if active { while flag == 0 { ... } }` to converged plane-wide `sync_plane()` + `plane_any(active && flag == 0u32)` while strictly preserving `Packed32` / `Split64` device Release/Acquire publication ordering and non-commutative combine semantics. Eliminated a deterministic `sm_120` hang (>1800 s → 7.60 s pass; 158/158 core pytest passing on live Blackwell; 0 `synccheck`/`racecheck` hazards on RTX 3080).
- **Related `cubecl_torch` fixes from the same campaign (outside `sources/`):**
  - `cubecl_torch/native/bridge/src/composed/retention.rs` (bead `5ue`): switched single-pass `HeldRow` full-domain loads from `streaming=true` (`ld.global.nc.L1::evict_first`) to normal caching (`streaming=false, retained=false`), keeping `evict_last`/`evict_first` for multi-pass `Streaming`. Eliminated L2 thrashing on 48–96 MB L2 GPUs (`var_mean-bfloat16-2048x8192-normal` dropped `23.6 µs (2.79×) → 7.3 µs (0.88×)` on live Blackwell; overall composed median `1.048× → 0.994–1.004×`).
  - `cubecl_torch/inductor/choices.py`: kept dynamic `planning_hints[numel]` on the same side of `multi_processor_count` on `major >= 10` so Inductor's `32768 → 40960` no-split threshold does not falsely split short dynamic reductions on Blackwell.
- **Fork sync (Ada/Blackwell qualification, 2027-01-01):**
  - `sources/cubek` (upstream `89e86be8f18d9db2a90cea2a36e1ac13fdb249e4`) → `Enferlain/cubek` `main` @ `51a0c1902bcff7322e12668fd807b5e012da9497` (`sources/cubecl` unchanged @ `d41fe0b09528c5c7f5657b7941ff52dafc4eb910`)

## Per-stream concurrent locking on `Transport::CallingThread` (bead `zah.3`, 2027-01-01)

- **Root cause (`nsys --trace=cuda,osrt` on 4 threads × 500 launches, RTX 3080):** `Transport::CallingThread` serialized the entire `CudaComputeServer` behind a single per-device `parking_lot::ReentrantMutex` held across `cuLaunchKernel` and acquired a second time for `client.check(&handles)`, causing **7,566 `futex` calls (644.2 ms total wait)** vs **0 `futex` calls** on native PTX (`300.8 µs` per-thread / `75.95 µs` aggregate on `row_sum` vs `19.1 µs` / `5.91 µs` on native PTX).
- **`sources/cubecl` changes:**
  - **`cubecl-common`** (`device/handle/{base,mod,reentrant,selected}.rs`, `sync/base.rs`): replaced `ReentrantMutexDeviceHandle`'s exclusive mutex with a custom `ReentrantRwLock` on `parking_lot::RawRwLock` (`try_submit_shared` takes a shared device read lock when no exclusive writer is active and returns `None` if the calling thread already holds the exclusive write lock, avoiding read-after-write deadlocks and `&T`/`&mut T` aliasing; `ReentrantWriteGuard`/`ReentrantReadGuard`/`DeviceGuard` are thread-affine `!Send` via `PhantomData<*const ()>`; `insert()` drops any map borrow before calling `state_new.utilities()`; `DeviceHandle::cast_ref` is `Option<fn(&dyn Any) -> &S>`, defaulting to `None`; `Transport::Channel` returns `None` unchanged); exported `MutexGuard` and added zero-cost `Mutex::get_mut()`.
  - **`cubecl-server`** (`stream/event/{event_stream,multi_stream,resolved,aligner,mod}.rs`, `stream/pool_tainter.rs`, `device_events/profiler.rs`, `compiler/{kernel_cacher,kernel_resolver,loader}.rs`, `deferral/{deferrer,deferred_server}.rs`, `memory_management/drop_queue/queue.rs`, `command/base.rs`): wrapped `EventStream`'s state in a per-stream `Mutex` (zero-cost `get_mut()` on exclusive `&mut self` server paths), added `MultiStream::{has_no_failures, lock_stream, record_concurrent_failure, drain_pending_concurrent_failures}` with atomic `PendingConcurrentFailures` published before lock release and drained at every exclusive `MultiStream` entry point (including `ensure_written(&mut self)`), `PoolTainter::ensure_written` empty-graph fast path, `EventProfiler::is_empty`, `KernelLoader::get_loaded_concurrent`, `LaunchDeferrer::is_idle`, and `DeferredServer` conditional `concurrent_access()` + concurrent forwarding.
  - **`cubecl-runtime`** (`server/base.rs`, `client/{base,launcher,reader}.rs`, `execution/issued.rs`): added unforgeable type-parameterized `ConcurrentServerAccess<S>` (`unsafe fn opt_in()`) + `Server::concurrent_access()` (default `None`, so non-participating `!Sync` servers never have `&S` created or `try_*_concurrent` invoked concurrently), `ConcurrentLaunchOutcome::{Launched, Fallback, Failed}`, `unsafe fn try_*_concurrent` methods, and `Server::drain_concurrent_failures`; wired `Launcher::submit_prepared`, `Launcher::submit`, `Reader::check`, and `ComputeClient::register_external` through `try_submit_shared` with non-retried failure draining on `Failed`.
  - **`cubecl-cuda`** (`compute/{server,context,stream}.rs`, `tests/bound_streams.rs`): opted `CudaComputeServer` in via `ConcurrentServerAccess::opt_in()`, implemented `dispatch_loaded_concurrent` (delegating `bindings.forbidden_writes(kernel.io.as_deref())`, re-checking `has_no_failures()` after locking `event_stream`, and publishing post-submission failures into `PendingConcurrentFailures` before releasing stream/shared locks), `try_launch_prepared_concurrent`, `try_launch_concurrent`, `try_check_concurrent`, and `try_register_external_concurrent`; added multi-stream, same-stream, forbidden host-memory write (warm + prepared), and deterministic `cuLaunchKernel` failure-publication regressions in `bound_streams.rs`.
- **Bridge (`cubecl_torch/native/bridge/src/device.rs`):** split `Bridged::handles` into per-stream `BoundStream` caches so registering/forgetting unseen tensor pointers on one stream never contends with concurrent warm launches on other streams.
- **Verification & dual-GPU captures (`cubecl_torch/testing/results/warm-dispatch/zah3-threaded-{3080,3090}.json`):**
  - `nsys` (4 threads × 500 `row_sum`, RTX 3080): **`futex` 7,566 calls (644.2 ms) → 0 calls (0.0 ms)**; wall `217.3 ms → 24.5 ms`.
  - RTX 3080 (`zah3-threaded-3080.json`, idle GPU, `PYTHON_GIL=0`): `row_sum_f32_static` `300.81 → 20.89 µs` per-thread wall (**14.4×**; `5.37 µs` min / `11.14 µs` median agg, `186.1k/s` peak; occasional ~15 ms WSL2/WDDM single-thread tail stalls hit short 200-launch rounds); `ln_welford_f32_static` `302.84 → 17.01 µs` per-thread wall (**17.8×**) / `76.03 → 4.82 µs` median agg (**207.7k/s**, **15.8×**, `240.5k/s` peak) — matching native PTX `add_f32_static` (`14.29 µs` wall / `4.66 µs` agg / `214.4k/s`).
  - RTX 3090 (`zah3-threaded-3090.json`, idle GPU, `PYTHON_GIL=0`): `row_sum_f32_static` `292.18 → 19.83 µs` per-thread wall (**14.7×**) / `74.12 → 8.17 µs` median (`4.57 µs` min agg, `218.8k/s` peak); `ln_welford_f32_static` `243.89 → 17.29 µs` per-thread wall (**14.1×**) / `4.78 µs` median agg (**209.4k/s**, `228.2k/s` peak).
  - Rust suites: `cubecl-common` **326/326**, `cubecl-runtime` **PASS** (incl. non-participating `!Sync` server, opted-in concurrent check, and non-retry failure-drain regressions), `cubecl-server` **648/648** (incl. pre-drain `PendingConcurrentFailures` regression), `cubecl-cuda` (`bound_streams` **8/8** incl. competing two-thread failure-publication regression, `prepared_kernel` **7/7**, `fp_compilation` **1/1**); `cubecl-wgpu` and `cubecl-cpu` compile cleanly; `cargo clippy -- -D warnings` clean across all modified crates; GPU pytest (`test_fast_dispatch`, `test_prepared_bridge`, `test_cuda_graph_capture`, `test_cubek_bridged`, `test_welford_compose`, `test_matmul_templates`, `test_contracts_runtime`): all passing (0 failed).
- **Fork sync (`zah.3`, 2027-01-01):**
  - `sources/cubecl` (upstream `56c1012c571d1ffde8b9dbc95830aad55ef30b02`) → `Enferlain/cubecl` `main` @ `1405275241f82ead88bac4bff520308ec6e523d5` (`sources/cubek` unchanged @ `51a0c1902bcff7322e12668fd807b5e012da9497`)
