# Design

## Context

See [proposal.md](proposal.md) for motivation and baseline profiling numbers (`pytortch-backend-experiments-17v`).

Current warm-launch architecture across the four execution paths:
- **Inductor entry (`cubecl_torch/inductor/tuning.py`):** `AutotunedKernel.__call__` acquires a module-global `LOCK`, enters `torch.cuda.device(self.device)`, calls `baseline.kernel.geometry(scalars)`, calls `legality.signature(...)` (which re-runs `composed_operand` → `resolve_layout` → affine/reduction AST walks), computes `shape_bucket`, and looks up `self._local_keys`.
- **Native descriptor kernels (`cubecl_torch/runtime/launch.py`):** `LoadedKernel.__call__` acquires `self._lock`, calls `_capturing(self.device)` (entering `torch.cuda.device` again), runs `_validate(scalars, tensors)` (checking equal output pointers only, not byte-interval overlap, and element spans), enters `torch.cuda.device` a third time in `_enqueue`, calls `tensor.record_stream(stream)` on every tensor plus `info`, allocates `C.create_string_buffer(2048)`, and invokes `stage5_launch`.
- **Bridged kernels (`cubecl_torch/inductor/bridged.py`, `cubecl_torch/runtime/bridge.py`):** `BridgedKernel`, `FusedKernel`, and `ComposedKernel` run `contract._validate`, discard its extracted pointers/spans, and then `ComposedKernel` runs `bridge._validate_composed_runtime` a second time (which checks stronger byte-interval output overlap and byte spans). Dynamic `ComposedKernel._launch` also re-runs `composed_operand`, `json.dumps`, and `cubek_qualification_reason` per call.
- **Rust bridge + CubeCL/CubeK (`cubecl_torch/native/bridge`, `sources/cubecl`, `sources/cubek`):** Every warm `bridge_reduce_launch` / `bridge_composed_reduce_launch` hashes multi-KB JSON strings in `COMPOSED_CACHE`, clones and serializes `serde_json::Value::Array` in `composed.rs:3025-3026`, runs `R::prepare()` and `Arg::realize()` (locking `KEPT_DERIVATIONS` and cloning `TileSpec`/`Geometry`), builds a fresh `KernelId` whose `Info` hashes the entire comptime struct via `StableHasher` (`xxh3`), and calls `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` in `CudaContext::execute_task` on every launch.

In contrast, Inductor+Triton (`CachingAutotuner`) settles into a single cached fast launcher with zero per-call layout/legality work, runs `cuFuncSetAttribute` once at module load, and passes dynamic extents as plain runtime arguments to a compiled launcher without per-shape re-analysis.

## Goals / Non-Goals

**Goals:**
- Preserve a reproducible pre-optimization profiling baseline (scripts + raw measurements) before modifying runtime code.
- Bring warm host dispatch of pointwise, plain reduction, fused reduction, and static/dynamic composed reduction kernels into parity with Inductor+Triton across raw FFI, kernel-wrapper, and full `torch.compile` end-to-end layers.
- Improve *both* static/repeated dynamic shapes *and* previously unseen dynamic shapes by eliminating redundant per-launch work at its source (not merely hiding slow code behind unbounded caches).
- Unify runtime validation around the stronger combined safety contract with zero relaxation of per-launch guards.
- Keep all prepared launch mechanisms inside CubeCL and CubeK's ecosystem architecture (platform-independent server/client seam, no parallel CUDA driver path in the bridge).
- Guarantee strict free-threaded safety (`PYTHON_GIL=0`), bounded memory under dynamic shape sweeps, and safe CUDA graph capture/replay lifetime.

**Non-Goals:**
- Changing GPU kernel codegen, reduction algorithms, tiling policies, or numerical accumulation orders.
- Expanding operator, layout, masking, or fusion semantic coverage.
- Altering PyTorch Dynamo/AOTAutograd/Inductor's shared `~71–85 µs` wrapper overhead outside `cubecl_torch`.

## Decisions

### 1. Reproducible Profiling Baseline & Layered Gate Harness

Create a reproducible benchmark & profiling script under `cubecl_torch/testing/dispatch_benchmark.py` and record the pre-optimization baseline JSON/summary under `cubecl_torch/testing/results/warm-dispatch-baseline.json` before any runtime code edits.

- **Three distinct latency layers** measured per workload on RTX 3080 (with RTX 3090 confirmation at final gate), matched against Inductor+Triton where applicable:
  1. **Raw FFI launch:** `stage5_launch`, `bridge_test_add_one`, `bridge_reduce_launch`, `bridge_fused_reduce`, `bridge_composed_reduce_launch` (and prepared variants once added) at matched queue depth.
  2. **Kernel wrapper (`AutotunedKernel` / `LoadedKernel` / `BridgedKernel` / `ComposedKernel`):** direct warm calls isolating Python dispatch + validation + marshaling + FFI.
  3. **Full `torch.compile` end-to-end:** warm compiled callable loops (`add`, `row_sum`, `softmax`, `layer_norm` Welford static, `layer_norm` Welford repeated dynamic, `layer_norm` Welford unseen dynamic sweep).
- **Additional verification dimensions at gates:** free-threaded multi-thread concurrent launch (4–8 threads, separate streams, mixed repeated + unseen shapes), CUDA graph capture & replay (including post-eviction replay), cross-stream storage reuse under memory pressure, and matched training scoreboards (`scoreboard/`).

*Alternative considered:* relying on ad-hoc command-line snippets and `host_overhead.py` alone. Rejected because `host_overhead.py` only compares Stage 5 vs `LoadedKernel` on native kernels and misses `AutotunedKernel`, bridged/composed paths, unseen dynamic shapes, and Triton comparison.

### 2. Unified Launch Validation Contract

Consolidate `LoadedKernel._validate` (`cubecl_torch/runtime/launch.py`) and `bridge._validate_composed_runtime` (`cubecl_torch/runtime/bridge.py`) onto one shared validation helper/contract so every launch path enforces the **stronger combined contract** once per launch:

- **Combined checks enforced on every launch:**
  1. Argument counts (tensors, scalars) and scalar slot packing / i64 range / positive index domain (`LoadedKernel`).
  2. Effect refusal (no RNG or mutation on composed/bridged paths; checked once at construction for immutable descriptor metadata, and verified on direct public API calls).
  3. Device match (every tensor on target device) and dtype match against declared buffer dtypes.
  4. Non-negative strides and descriptor offset; exact `tensor.shape == desc_size` and `tensor.stride() == desc_stride`; expected extent guards (`LoadedKernel`).
  5. **Byte-accurate storage bounds:** compute `tensor_span_bytes = _span_bytes(t)` and `desc_span_bytes = desc_span_elems * elem_size`, require `max(tensor_span_bytes, desc_span_bytes) <= storage.nbytes() - storage_offset * elem_size`.
  6. **Stronger aliasing rule (preserving `_validate_composed_runtime`):** for every non-empty output buffer `i` and every other buffer `j != i` sharing `storage.data_ptr()`:
     - If `j` is not an output → refuse (`output aliases input`).
     - If `j` is an output with `span_bytes[j] > 0` → refuse if byte intervals `[ptr_i, ptr_i + span_i)` and `[ptr_j, ptr_j + span_j)` overlap (`max(ptr_i, ptr_j) < min(ptr_i + span_i, ptr_j + span_j)`). Disjoint slices of one shared storage remain permitted.
  7. **Composed logical-vs-physical domain agreement:** contiguous reduction stride (`stride == 1` when `dim > 1`), `prod(outer.dims) == expected_outer`, `reduction.dims[0] == expected_red`.
- **Single-pass execution from wrappers:**
  - `LoadedKernel._validate` returns `(metadata_key, n, ptrs, span_bytes, grid)` using the unified byte-span and byte-interval aliasing checks.
  - Static-layout descriptors (`scalars == ()`) precompute the expected `(size, stride, offset, desc_span_bytes, dtype)` tuple once at `LoadedKernel.__init__` time instead of re-evaluating ASTs per call. Dynamic descriptors cache evaluated layouts in a bounded thread-safe cache (cap 256, deterministic LRU eviction) keyed by `packed_scalars`.
  - `ComposedKernel` validates once via the unified validator (plus cached/checked logical-vs-physical domain agreement for the resolved layout) and passes the validated `(device_idx, ptrs, span_bytes)` into an internal `_composed_reduce_launch_validated` bridge entry point.
  - Direct callers of public `bridge.composed_reduce_launch(...)` continue to run the full unified validator directly — zero weakened public entry points.

*Alternative considered:* bypassing `_validate_composed_runtime` and relying solely on `LoadedKernel._validate`. Rejected because `LoadedKernel._validate` missed partial byte-interval overlap between outputs and element-vs-byte span edge cases.

### 3. Aligned Caller-Tensor `record_stream` Policy & Internal Buffer Lifetimes

Align `LoadedKernel` (`cubecl_torch/runtime/launch.py`) with the existing `runtime-bridge` spec (`bridge.py` `RECORD_STREAM`):

- **Caller-owned tensors:** Read `CUBECL_RECORD_STREAM` (same env var / default `False` as `bridge.py`, or shared helper in `cubecl_torch/runtime/`) at load time, with an optional per-call `record_stream=None` keyword override. Default `False` matches PyTorch operators and Inductor+Triton (caller records on cross-stream handoffs; opt-in records every caller tensor on the launch stream).
- **Internally owned `LoadedKernel._metadata` (`info` device tensors):**
  - `_metadata` entries are bounded (cap 256, FIFO / miss-only eviction) so dynamic workloads cannot grow metadata memory without bound.
  - First upload records a CUDA `ready` event on the uploading stream; every consuming stream waits on `ready` until `ready.query()` confirms upload completion (unchanged).
  - Retain **unconditional `info.record_stream(stream)`** initially on internally owned `_metadata` tensors (1 call vs `N + 1` previously). This guarantees that even if a `LoadedKernel` instance is garbage-collected or a dynamic `_metadata` entry is evicted while GPU launches on non-default streams are still queued, PyTorch's caching allocator will not reclaim `info`'s storage prematurely. (Any later attempt to optimize away `info.record_stream` is out of scope unless proven safe across `LoadedKernel` destruction and eviction.)
- **Internally owned workspaces (`bridge.allocate_workspace`):**
  - Allocated via `torch.empty` / `torch.zeros` on the launch's current stream. Because allocation, kernel execution, and Python-reference drop all happen on the same stream (stream-ordered caching allocator), PyTorch's allocator guarantees the workspace memory is not recycled on another stream without synchronization, matching PyTorch's own temporary buffer lifetime. When a workspace is passed in by a caller, it follows the caller-tensor `record_stream` rule; if opt-in `record_stream` is enabled, all tensors including workspace are recorded.
- **Verification:** Dedicated memory-pressure cross-stream stress tests for both `LoadedKernel` (caller-recorded default, opt-in runtime-recorded, and multi-stream internal `_metadata` reuse under allocator pressure) and bridged workspaces.

### 4. Bounded Thread-Safe Warm Dispatch Caching & Thread-Owned Scratch (Python)

- **`AutotunedKernel` (`cubecl_torch/inductor/tuning.py`):**
  - Replace the coarse global `with LOCK, torch.cuda.device(self.device):` on every warm call with a lock-free fast-path read over an immutable snapshot (`self._fast_dispatch`) tied to a monotonic `self._selection_version` counter (incremented whenever `self.selections` is mutated or cleared, or via a lightweight check when `self.policy` is non-diagnostic and `not self.effect_bypass`).
  - **Exact alignment classification & geometry/legality scalar split:**
    - Preserve the **complete 5-class pointer-alignment tuple** from `legality.signature` (`tuple(16 if not p else min(16, p & -p) for p in ptrs)` → `{1, 2, 4, 8, 16}` per tensor, never a binary 16-byte predicate, because FP16/BF16 vector4 and FP32 vector2 depend on 8-byte alignment and scalar FP32 on 4-byte alignment).
    - At `AutotunedKernel.__init__`, statically classify declared scalar slots into **geometry/legality-dependent slots** (referenced by `outer`, `reduction_extent`, buffer `size`/`stride`/`offset`, load/store indices, column `extent_reason`, or `reduction_context`) vs **ordinary runtime computation operand slots** (e.g., `eps`, `lr`, scale constants). Key fast dispatch only on `(canonical_geom_scalars, alignment_tuple)` using canonical packed i64 slot representations (matching `LoadedKernel.slots` / `bridge._pack_scalars`) so changing an ordinary operand scalar (such as an LR schedule) hits the cache cleanly and binds the updated operand value at launch.
  - **Lock-free-compatible bounds & eviction (static and dynamic):**
    - Exact LRU requires mutating recency order on every read hit, which conflicts with lock-free immutable snapshot reads. Instead, use **bounded FIFO** (or miss-only approximate eviction, mutating only on cache misses under the per-kernel lock before publishing a fresh immutable snapshot dict reference atomically so concurrent 3.14t readers never lock or see partial mutation).
    - Enforce an explicit upper bound (`MAX_DISPATCH_CACHE = 256`) on **both static and dynamic** dispatch caches (a static kernel with $B$ buffers can still observe up to $5^B$ alignment tuples).
  - **Zero skipped safety checks:** A fast-path hit only skips `legality.signature()`, `shape_bucket()`, and `self._local_keys` SHA-256 lookup — it immediately invokes `compiled_winner(scalars, *tensors)`, which runs the full unified per-launch safety validation.
  - **Special cases kept on slow path:** diagnostic policies, `effect_bypass`, `geometry == 0`, `reduction_context` admission transitions (keyed into `canonical_geom_scalars` so transitions always miss cleanly), and any alignment/scalar miss.
- **`ComposedKernel` & `BridgedKernel` (`cubecl_torch/inductor/bridged.py`):**
  - Bound all caches — static and dynamic (`_resolved` candidate cache, dynamic `canonical_geom_scalars -> (resolved_layout, layout_bytes, qualification_ok)` cache, `_rows` cache, per-kernel prepared handle map) — to `256` entries each with bounded FIFO / miss-only eviction under a per-kernel lock plus immutable snapshot publication for lock-free reads. Key only on canonical geometry/legality scalars (never ordinary operand scalars).
  - Pre-encode all static strings (`candidate`, `dtype`, `semantic`, `layout`) at `__init__`.
  - Remove per-call `with self._lock:` around the entire warm launch where thread-safe state permits; protect only cache miss mutation and `_launch_count` / `_prepared` diagnostic state (using lock-free or atomic/locked counter updates that do not serialize GPU enqueue across concurrent threads).
- **Redundant `torch.cuda.device(self.device)` elimination:**
  - In `LoadedKernel`, query `torch.cuda.current_stream(self.device)` and `torch.cuda.is_current_stream_capturing()` directly without stacking 3–4 nested `with torch.cuda.device(self.device):` context managers (Inductor's generated `call()` already enters `torch.cuda._DeviceGuard(dev)` + `set_device(dev)`; direct callers passing a non-current device still switch only when `torch.cuda.current_device() != self._device_index` and restore on exit, preserving the "leave current device unchanged" contract).
- **Thread-owned scratch buffers (free-threaded 3.14t safety):**
  - Never store mutable ctypes argument arrays or `C.create_string_buffer(2048)` on a kernel instance.
  - Use a module-level `threading.local()` for per-thread reusable `err_buf` (`create_string_buffer(2048)`) and cache only **immutable** ctypes array *types* (`_U64_ARRAY_TYPES[n] = C.c_uint64 * n`, `_I64_ARRAY_TYPES[n] = C.c_int64 * n`) — never shared mutable array instances.

### 5. Ecosystem-Native Prepared Launch in CubeCL & CubeK

Per `runtime-bridge` ("Platform independence of the design") and our rule to fix bottlenecks in the ecosystem rather than building a parallel CUDA driver path in `cubecl_torch/native/bridge`:

#### 5a. CubeCL ecosystem hot-path fixes (benefits all launches, including unseen dynamic shapes)
1. **Cached `Info` hash (`sources/cubecl/crates/cubecl-runtime/src/id/info.rs`):**
   - Compute `stable_hash: StableHash` (`u128`) once inside `Info::new(value)` and store it alongside `value: Arc<dyn Keyable>`.
   - `Info::hash` writes `self.type_id` and `self.stable_hash` in O(1) instead of running `xxh3_stateful_update` over the entire `TileSpec`/`ComposeProgram` tree on every `KernelLoader::load` lookup.
2. **One-time `cuFuncSetAttribute` at module load (`sources/cubecl/crates/cubecl-cuda/src/compute/{modules.rs,context.rs}`):**
   - In `CudaModules::load`, configure `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` once when `artifact.shared_mem_bytes > 0` (matching Triton's `driver.c:309–330` pattern) right after `cuModuleGetFunction`.
   - Remove the per-launch `set_function_attribute` call from `CudaContext::execute_task`.
   - *Platform counterparts:* HIP (`cubecl-hip`) sets `hipFuncSetAttribute` once at module load; Metal (`cubecl-metal`) and wgpu (`cubecl-wgpu`) set threadgroup/workgroup memory sizes on pipeline creation (`MTLComputePipelineState` / `ComputePipeline`), so they already have zero per-launch attribute calls.

#### 5b. Platform-independent Prepared Launch seam in CubeCL (`cubecl-runtime` / `cubecl-server` / `cubecl-cuda`)
Add a first-class, value-owned prepared kernel launch seam on `Server` (`sources/cubecl/crates/cubecl-runtime/src/server/base.rs`) and `Client` (`sources/cubecl/crates/cubecl-runtime/src/client.rs`) that requires **no per-backend handle table** and keeps portable fallback storage in one place:

- **Owned `PreparedKernel` value (`cubecl-runtime`):**
  ```rust
  #[derive(Clone)]
  pub struct PreparedKernel {
      inner: Arc<PreparedKernelInner>,
  }
  enum PreparedKernelInner {
      /// Single portable fallback stored directly inside `PreparedKernel` — zero handle tables
      /// duplicated across HIP, Metal, or wgpu servers.
      Fallback(Box<dyn CubeKernel>), // or Arc<dyn CubeKernel> wrapped via a small SharedKernel adapter
      /// Backend-specialized prepared executable scoped to `device_id`.
      Backend {
          device_id: DeviceId,
          kernel_id: KernelId,
          executable: Arc<dyn Any + Send + Sync>,
      },
  }
  ```
  - `Server::prepare_kernel(&mut self, kernel: Box<dyn CubeKernel>, stream_id: StreamId) -> Result<PreparedKernel, ServerError>`:
    - **Single portable default implementation on `Server`** (automatically serves HIP, Metal, and wgpu with zero duplicated handle-management code): wraps `kernel` into `PreparedKernel::Fallback(...)`, and the default `Server::launch_prepared` delegates directly to `self.launch(...)`.
    - **CUDA (`CudaServer`) specialization:** compiles/loads via `self.ctx.load_kernel(&*kernel, &id, &self.streams.logger)` once (triggering the compilation observer, persistent disk cache, spill checks, and provenance identically to `launch`) and returns `PreparedKernel::Backend { device_id: self.device_id, kernel_id: id.kernel, executable: Arc::new(CudaPrepared { compiled }) }`.
    - **Platform counterparts (HIP, Metal, wgpu):** HIP (`HipServer`), Metal (`MetalServer`), and wgpu (`WgpuServer`) work immediately via the single portable default on `Server`, and each can later specialize `prepare_kernel` / `launch_prepared` by storing its own immutable compiled handle (`HipCompiledKernel`, `MTLComputePipelineState`, `Arc<wgpu::ComputePipeline>`) inside `PreparedKernel::Backend` without adding any per-backend handle tables.
  - `Server::launch_prepared(&mut self, prepared: &PreparedKernel, count: CubeCount, bindings: KernelArguments, stream_id: StreamId, launch_mode: LaunchMode)`:
    - In `CudaServer`, verifies `device_id == self.device_id`, downcasts `&CudaPrepared` in O(1) (pointer deref, zero map lookup, zero `KernelId` hashing), and executes through `CudaServer`'s exact `WriteScoped`, `PeerLaunch`, `MultiStream::resolve`, `CallerAllocator`, `ContextGuard` / `unsafe_set_current`, `LaunchMode`, and graph-capture pipeline (`launch_checked`) — zero parallel CUDA driver path.
  - **Why value-owned `Arc` eliminates eviction races completely:** There is no server-side prepared-handle table and no `release_prepared` IPC. Dropping a `PreparedKernel` simply decrements an `Arc` refcount once every active launch finishes; eviction in the bridge can never invalidate an executable still referenced by an active launch.
- **Avoid redundant `cuCtxSetCurrent` when already current (optional micro-win inside `CudaContext`):** Measure empirically via `nsys` (`cuCtxSetCurrent` was `1.35 µs` in baseline) and keep only changes that are strictly faster and preserve exact `ContextGuard` semantics.

#### 5c. Reusable Prepared Launchers in CubeK (`sources/cubek/crates/cubek-reduce`)
- **`PreparedReduceLaunch` & `PreparedComposeLaunch`:**
  - Separate one-time preparation (`prepare_launch(&client, ...)`: runs `R::prepare()`, derives `TileSpec`s once, constructs static `Info` / `KernelId` once, calls `client.prepare_kernel(...)` to obtain an owned `PreparedKernel`, precomputes static `CubeCount` and invariant `info` metadata words) from per-call execution (`launch_prepared(&client, runtime_buffers, runtime_scalars, workspace)`).
  - **Geometry/legality vs runtime operand scalars:** Preparation depends only on geometry/legality-relevant scalar slots (in canonical i64 representation); every `launch_prepared` call binds **all** current canonical packed runtime scalars (including changing float64 computation operands like `eps` or `lr`), current buffer handles, and current workspace handles.
  - For **static sizes (`static_sizes = true`)**: `CubeCount`, `TileSpec`s, and static `info` words are 100% invariant; per-call launch builds only the small `KernelArguments` buffer handle list (plus runtime operand scalar words / workspace handles if any) and invokes `client.launch_prepared(&self.kernel, ...)`.
  - For **dynamic sizes (`static_sizes = false`)**:
    - Repeated dynamic geometries reuse a prepared launcher keyed by `(program, candidate, geometry, canonical_geom_scalars, static_sizes=false, fp)` while rebinding all runtime pointers, runtime operand scalars, and workspace per call.
    - Even on **previously unseen dynamic shapes**, `Info` cached hashing + load-time `cuFuncSetAttribute` + precomputed `ComposedBody` element-op strings (verified independently at Gate 2A) eliminate the heaviest per-launch overhead immediately.

#### 5d. Thin Handle Table & Zero-Serialize `ComposedBody` in `cubecl_torch/native/bridge`
- **Eliminate per-launch JSON cloning in `composed.rs:3025-3026`:** Precompute the serialized/canonical element-op payload strings once in `ComposedBody::new` so `ComposedProgramArg` clones an `Arc<str>` (or copies an ID) instead of cloning `serde_json::Value` `BTreeMap` trees and calling `.to_string()`.
- **Bounded Prepared Handle Table in `lib.rs`:**
  - Add FFI functions:
    - `bridge_prepare_reduce(...) -> handle_id: u64`
    - `bridge_prepare_fused_reduce(...) -> handle_id: u64`
    - `bridge_prepare_composed_reduce(...) -> handle_id: u64`
    - `bridge_launch_prepared(device, stream, handle_id, ptrs, bytes, count, scalars, scalar_count, ws_...,) -> i32`
    - `bridge_release_prepared(device, handle_id) -> i32`
  - **Ownership hierarchy across bridge, server, modules, metadata, and captured graphs:**
    1. **Bounded prepared-state caches (CPU-side, evictable):** Per-device bridge handle table (`MAX_PREPARED_HANDLES = 1024`, bounded FIFO / approximate-LRU eviction, `RwLock`, monotonic non-reused `u64` handle IDs) and parsed-descriptor caches (`COMPOSED_CACHE`, `FUSED_CACHE`, cap 1024). Each handle slot stores `Arc<PreparedEntry>`, which owns its `PreparedReduceLaunch`/`PreparedComposeLaunch` and value-owned `PreparedKernel`.
    2. **Active launches:** `bridge_launch_prepared` resolves `handle_id` **first**, under a brief read lock, cloning `Arc<PreparedEntry>` and dropping the lock **strictly before** binding the stream, allocating workspace, or enqueuing any GPU work.
       - If `handle_id` is absent/evicted, `bridge_launch_prepared` immediately returns `BRIDGE_ERR_STALE_HANDLE` with **zero GPU work enqueued**. Python retries (re-prepare + relaunch) **only** on `BRIDGE_ERR_STALE_HANDLE` (never on post-enqueue errors).
       - If another thread concurrently evicts or releases `handle_id` after `Arc<PreparedEntry>` was cloned, the map drops its `Arc`, while the active launch retains its own `Arc<PreparedEntry>` (and thus its owned `PreparedKernel`) until the launch returns — zero invalidation race.
    3. **Compiled-artifact retention (device-lifetime, distinct from prepared-state caches):** Loaded `CUmodule` and `CUfunction` handles remain owned by `CudaServer`'s `KernelLoader` for the device's lifetime (never unloaded by prepared-state cache eviction or `bridge_release_prepared`). Distinct compiled kernel count for dynamic workloads is bounded by kernel structure/candidate set rather than raw extents when `static_sizes = false`.
    4. **Device metadata & captured CUDA graphs:** Any device metadata (`info` buffers) or workspace buffers allocated during CUDA graph capture are allocated via `CallerAllocator` from PyTorch's CUDA graph memory pool, completely independent of `PreparedEntry` and `PreparedKernel` lifetime. Releasing or evicting a prepared handle therefore never invalidates an already-captured CUDA graph or in-flight stream launch.
    5. **Runtime-dependent binding on every launch:** `bridge_launch_prepared` always binds the current call's `stream`, `ptrs`/`bytes`, all canonical packed `scalars` (both geometry and runtime computation operands), and per-launch `workspace` pointers/sizes (updating runtime-dependent metadata words whenever `static_sizes == false` or runtime scalars are present).

## Risks / Trade-offs

- **[Risk] Stale cache hit in `AutotunedKernel` after selection table mutation, alignment class change, or dynamic realization boundary crossing** → **Mitigation:** Include a monotonic `_selection_version` check on every fast-path hit, encode the complete 5-class alignment tuple (`{1, 2, 4, 8, 16}` per buffer) computed per call from live `data_ptr()`, key only on canonical packed geometry/legality scalars (including `reduction_context` admission bool), and test 8-byte/4-byte/2-byte alignment transitions, ordinary scalar changes, selection clears, and dynamic realization transitions explicitly.
- **[Risk] Cross-stream use-after-free after aligning `LoadedKernel` caller `record_stream` default to `False` (including on `LoadedKernel` GC or `_metadata` eviction)** → **Mitigation:** Keep caller-owned tensors opt-in (matching PyTorch/Triton/bridge) while retaining unconditional `info.record_stream(stream)` on internally owned `_metadata` tensors so internal metadata survives both `LoadedKernel` destruction and cache eviction while GPU work is queued. Add dedicated cross-stream memory-pressure tests covering default (caller-recorded), opt-in (runtime-recorded), and `LoadedKernel` destruction/eviction while launches are queued.
- **[Risk] Free-threaded data races or hit-time lock contention on CPython 3.14t (`PYTHON_GIL=0`)** → **Mitigation:** Thread-local scratch (`threading.local()`) only, bounded FIFO / miss-only approximate eviction with atomic immutable snapshot dict publication (no hit-time mutation/locking), `RwLock` + `Arc<PreparedEntry>` + value-owned `PreparedKernel` in Rust, and a multi-threaded stress test running concurrent launches across repeated + unseen shapes + evictions with GIL disabled.
- **[Risk] Unbounded memory growth in static or dynamic caches** → **Mitigation:** Explicit bounds on every prepared-state cache (cap 256 for both static and dynamic Python caches; cap 1024 for Rust prepared handle table and parsed-descriptor caches) with FIFO / approximate-LRU eviction and pre-enqueue-only stale-handle re-preparation tests; explicitly distinguish these bounded CPU caches from device-lifetime `KernelLoader` compiled-artifact retention.
- **[Risk] Concurrent eviction invalidating a prepared executable during an active launch or breaking a captured CUDA graph** → **Mitigation:** Value-owned `PreparedKernel` (`Arc`) lives inside `Arc<PreparedEntry>` (no server handle table to race with), so active launches retain ownership through completion; `KernelLoader` retains `CUmodule`/`CUfunction` for the device lifetime and captured device buffers live in PyTorch's graph memory pool. Test concurrent eviction during active launches and post-eviction graph replay.
- **[Risk] Duplicate GPU execution from retrying a stale handle after partial enqueue** → **Mitigation:** Resolve `handle_id` strictly at entry of `bridge_launch_prepared` before touching the stream, allocating workspace, or enqueuing CUDA work; retry in Python strictly on `BRIDGE_ERR_STALE_HANDLE`.
- **[Risk] Prepared launch diverging from CubeCL's normal `launch` contracts (observer, numerics, capture, error claims)** → **Mitigation:** `prepare_kernel` uses `KernelLoader::load` (firing the observer and respecting `FpCompilation` / `StaticSizes`), and `CudaServer::launch_prepared` shares `launch_checked` / `WriteScoped` / `CallerAllocator` / `MultiStream` with `CudaServer::launch`. No parallel CUDA path exists in the bridge.
- **[Risk] Cache-only wins hiding slow unseen dynamic shapes** → **Mitigation:** Gate every phase — including an independent **Gate 2A** right after Task 4.1 (`Info` cached hash + load-time `cuFuncSetAttribute`) before building the full prepared-launch mechanism — on a benchmark matrix that explicitly separates static, repeated dynamic, and *previously unseen dynamic* geometries at all three latency layers (raw FFI, wrapper, E2E).

## Migration Plan

Implementation proceeds in five gated stages (each with its own correctness + layered latency measurement gate before advancing):
1. **Group 1 (Baseline):** Land the reproducible profiling & dispatch benchmark harness and record the pre-optimization RTX 3080 (and RTX 3090) baseline measurements.
2. **Group 2 (Unified Validation & `LoadedKernel` — Gate 1A):** Unified stronger validation contract, aligned `LoadedKernel` opt-in caller `record_stream` with unconditional internal `info.record_stream`, thread-local scratch, and nested device-guard cleanup.
3. **Group 3 (Inductor & Bridged Caching — Gate 1B):** Bounded FIFO / miss-only thread-safe caches (both static and dynamic) keyed by exact 5-class pointer alignment and canonical geometry/legality scalars in `AutotunedKernel` / `BridgedKernel` / `FusedKernel` / `ComposedKernel`, plus single-pass composed validation.
4. **Group 4A (Surgical Ecosystem Fixes — Gate 2A):** Cached `Info` hash + load-time `cuFuncSetAttribute` (+ zero-serialize `ComposedBody` precomputation). Measure Gate 2A independently before building the larger prepared-launch architecture.
5. **Group 4B + 5 (Ecosystem Prepared Launch & Bridge Wiring — Gate 2B) + Group 6 (Dual-GPU / Scoreboard Qualification):** Value-owned `PreparedKernel` seam on `Server`/`Client` (single portable fallback + `CudaServer` fast path), CubeK `PreparedReduceLaunch`/`PreparedComposeLaunch`, bounded Rust bridge handle table with pre-enqueue stale-handle retry, dual-GPU RTX 3080/3090 comparison vs Inductor+Triton, matched training scoreboards, manifest check, full `pytest -n 4`, and clean style/lint gates.

Rollback is straightforward: every phase is modular and preserves existing public APIs (`bridge_*_launch` remains intact alongside `bridge_prepare_*`/`bridge_launch_prepared`), and `CUBECL_RECORD_STREAM=1` restores eager caller-tensor recording at runtime if needed.
