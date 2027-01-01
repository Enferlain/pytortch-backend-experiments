# Design: Native Vectorcall Warm Dispatch (`eza`)

## Context

See `proposal.md` for motivation and empirical probe measurements.

Post-`17v` (`warm-runtime-dispatch`), raw C/Rust FFI launch floors are ~8.9–14.9 µs for native PTX (`stage5_launch`) and ~18.5–20.3 µs for prepared bridged kernels (`bridge_launch_prepared`), while warm Python wrapper calls spend ~42–110 µs across `AutotunedKernel`, `LoadedKernel._validate_core`, `CompiledKernel._launch_check`, prepared-handle caches, `torch.cuda.current_stream()`, and `ctypes` marshaling.

PyTorch Inductor's Triton path avoids this boundary cost using a PEP 590 vectorcall C++ extension (`torch._C._FastCudaLauncher`). Our empirical scratch probe (`_eza_probe`, RTX 3080, CPython 3.14t with `GIL enabled=False`) confirmed the same mechanism works cleanly for `cubecl_torch` while retaining full per-invocation safety validation:

- `add_f32_static`: wrapper **62.48 → 11.09 µs** (5.64×, 3.76 µs faster than `ctypes` raw FFI), E2E **177.69 → 83.51 µs** (vs Triton **101.27 µs**).
- `ln_welford_f32_dynamic_repeated`: wrapper **89.90 → 16.07 µs** (5.59×, 3.46 µs faster than `ctypes` raw FFI), E2E **210.84 → 143.49 µs** (vs Triton **128.00 µs**).
- 8-layer async multi-kernel graph (`add + LN × 8`): E2E **438.85 → 206.55 µs** (2.12×).
- All parity, lifetime (`weakref`), version-invalidation, pre-enqueue stale-handle, CUDA graph capture/replay, and 4-thread GIL-off stress checks passed.

## Goals / Non-Goals

**Goals:**
- Provide a thin, free-threaded (`Py_MOD_GIL_NOT_USED`) PEP 590 vectorcall C++ extension (`cubecl_torch/runtime/_fast_dispatch`) built alongside `launcher.c` in `cubecl_torch/native/build.sh` with zero CUDA toolkit header dependencies.
- Consume immutable, Python-precomputed resolved execution contracts (never duplicating symbolic rules, injectivity proofs, or cold compilation in C++).
- Cover all warm kernel launch families across three incremental checkpoints:
  1. Native PTX (`LoadedKernel`, `CompiledKernel`, `AutotunedKernel`)
  2. Prepared bridged reductions (`BridgedKernel`, `FusedKernel`, `ComposedKernel`), `ScanKernel`, and `SortKernel`
  3. `matmul_runtime` and `conv_runtime`, plus re-evaluation of bead `44m`
- Preserve 100% of unified validation, metadata readiness/lifetime/`recordStream`, versioned invalidation, pre-vs-post-submission error semantics, CUDA graph capture safety, and `kernel-runtime` layer independence.

**Non-Goals:**
- Optimizing unseen dynamic-shape misses (tracked separately as bead `lm1`).
- Porting `rules.py`, `legality.py`, `validation.py` periodic strided-view proofs, or cold compilation to C++.
- Modifying GPU PTX/codegen, CubeCL/CubeK microkernels, or CubeCL's per-device server mutex (`zah.3`).

## Decisions

### 1. Thin C++ PEP 590 Vectorcall Extension vs Cython / PyO3 / Inductor Codegen Bypass

**Decision:** Build a small, self-contained C++20 CPython extension (`cubecl_torch/native/fast_dispatch/`) compiled directly by `g++` in `cubecl_torch/native/build.sh`, exporting a PEP 590 vectorcall dispatcher type (`Py_TPFLAGS_HAVE_VECTORCALL`, `Py_MOD_GIL_NOT_USED`) and invoking `libcubecl_torch_launcher.so` and `libcubecl_torch_bridge.so` through resolved C function pointers.

**Rationale:**
- Zero extra build toolchain dependencies (`g++` and `.venv`'s Python 3.14t + PyTorch headers are already installed locally and in cloud build images; no Cython or PyO3/maturin wheel friction).
- Direct inline `THPVariable_CheckExact` + `THPVariable_Unpack` gives ~20–50 ns tensor metadata/storage access without Python method calls or `ctypes` marshaling.
- Keeps the runtime layer completely independent of Inductor/Dynamo (`runtime/_fast_dispatch` links only `libtorch_python`, `libtorch_cpu`, `libc10`, and `-ldl`).
- Preserves unified safety validation on every launch (both direct runtime and Inductor-generated calls), unlike an Inductor-only bypass that would weaken direct runtime safety or diverge from the `kernel-runtime` contract.

**Alternatives considered:**
- *Inductor-only unsafe launcher (skip validation on Inductor calls):* Rejected; violates `kernel-runtime` / `runtime-bridge` unified contract requirements and leaves direct `LoadedKernel` / bridge calls unoptimized.
- *Pure CPython C-API via `PyObject_VectorcallMethod` without `libtorch`:* Rejected; still incurs ~10–12 Python method dispatches per tensor (`device`, `dtype`, `shape`, `stride`, `untyped_storage`, `nbytes`, `storage_offset`, `data_ptr`), leaving ~15–25 µs on the table.
- *Rust PyO3 extension:* Rejected; PyO3 adds heavy Cargo/free-threaded ABI coupling and still requires C++ shims to read `THPVariable` / `c10::impl::DeviceGuardImplInterface`.

### 2. Isolated Pinned-PyTorch Interop Layer (`torch_interop.h`)

**Decision:** Confine all private PyTorch C++ headers (`THPVariable_CheckExact`, `THPVariable_Unpack`, `c10::impl::getDeviceGuardImpl`) and dynamic `libcuda.so.1` capture queries (`cuStreamIsCapturing`) to a single header `cubecl_torch/native/fast_dispatch/torch_interop.h` with explicit PyTorch major.minor version guards (`TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14`).

**Rationale:**
- Uses PyTorch's device-agnostic `c10::impl::DeviceGuardImplInterface` (`getDevice`, `uncheckedSetDevice`, `getStream`, `getStreamNativeHandle`, `recordDataPtrOnStream`) — requires **zero CUDA toolkit headers** (`<cuda.h>` / `<cuda_runtime_api.h>`), compiles cleanly in minimal containers, and maps cleanly onto HIP/Metal/XPU backends later.
- `THPVariable_CheckExact` automatically rejects custom `torch.Tensor` subclasses (e.g., `FakeTensor`, `DTensor`, wrapper subclasses), routing them safely to Python pre-submission.
- `cuStreamIsCapturing` is resolved lazily via `dlopen("libcuda.so.1")` (matching `launcher.c`), conservatively returning `true` (bail to Python) if resolution or driver call fails.
- Standard-layout C object split: `FastDispatcherObject` holds only `PyObject_HEAD`, `vectorcallfunc`, and a heap-allocated `DispatchImpl*` pointer so `offsetof(..., vectorcall)` is strictly standard-layout with zero `-Winvalid-offsetof` warnings.

### 3. Immutable Resolved Execution Contracts & Ownership Boundaries

**Decision:** Python remains the sole source of truth for symbolic rule evaluation, legality proofs, layout resolution, metadata building, and handle preparation. Once a geometry + alignment class has executed and passed Python validation (and for `CompiledKernel`, passed `_launch_check`; and for `LoadedKernel`, its `_MetadataEntry.complete` event has completed), Python publishes an immutable `std::shared_ptr<ResolvedContract>` into the dispatcher's bounded table (max 256 entries, FIFO eviction).

**Contract contents & invariants:**
- **Complete resolved contract identity (`F01`):** A resolved contract's lookup key covers the union of every scalar slot referenced by layout (`size`, `stride`, `offset`), `write_indices`, `loop_bounds`, `guards`, `extent`, `grid`, `info_scalars`, and `AutotunedKernel` legality/selection proofs, plus exact 5-class pointer alignments. Every key scalar uses its canonical packed `int64_t` bit pattern (exact FP64 bits via `memcpy`, distinguishing `+0.0` vs `-0.0` and NaN payloads rather than floating-point equality). Any unsupported contract form (slot count `> MAX_SCALARS`, `ndim > MAX_DIMS`, buffer count `> MAX_BUFS - 1`, or unprovable external checks) conservatively stays on the Python path.
- **Generation-checked publication & acyclic ownership (`F02`):** Publication checks `expected_version == current_version` strictly *under* the table's unique lock so an entry resolved under an old selection version can never be published after invalidation. In-flight launches that cloned a `std::shared_ptr<ResolvedContract>` while its version matched finish safely on that immutable contract while subsequent calls observe the bumped version. `AutotunedKernel` and `LoadedKernel` inherit `FastDispatcher` directly (zero `fallback_callable` pointer back to `self`), `winner` tracking uses an integer `winner_id` (zero `PyObject*` winner pointers in C++), and the only per-contract `PyObject*` retained is a leaf `uint64` internal metadata `torch.Tensor` (zero caller tensors, zero Python reference cycles, zero borrowed-reference lifetime hazards).
- **Vector/final `launch_check` parity (`CompiledKernel`):** `CompiledKernel._launch_check` invokes `legality.reason`, which depends only on `(geom_key, alignment)` plus static semantic/plan facts. `CompiledKernel` marks its internal `_launch_check` as contract-provable with explicit per-buffer required alignments (`min(16, vector_width * elem_size)`), so C++ enforces exact pointer alignment on every call without re-entering Python. Any external/custom `launch_check` attached directly to `LoadedKernel` disables fast-path registration and stays on Python.
- **Metadata readiness, lifetime, and `prepared()`/`batch()` bookkeeping (`F04`):** Native contracts are only registered after `entry.complete` is `True` (so `entry.ready` has completed on GPU and no cross-stream wait is needed). Every non-capturing native fast launch calls `guard_impl->recordDataPtrOnStream(meta_tensor.storage().data_ptr(), stream)` so internal metadata outlives queued GPU work even under cache eviction or wrapper GC. While `LoadedKernel.prepared()` is capturing `self._prepared` (`_for_batch_tid != 0`), an atomic bypass counter forces pre-submission fallback to Python so `prepared()`/`batch()` bookkeeping stays exact.
- **Calling-thread CUDA device restoration (`F04`):** `ScopedDeviceGuard` binds the target device context on first use per thread (matching `_tls_bound_devices()`) and unconditionally restores the calling thread's previous CUDA device on success, execution error, and pre-submission fallback.
- **Caller `record_stream` policy:** Honored identically — default `False`, opt-in via module-load `RECORD_STREAM` env var or per-call `record_stream=True` kwarg (explicit kwargs bail cleanly or invoke `recordDataPtrOnStream` for each user tensor).

### 4. Strict 3-Way Dispatch Status & No Post-Submission Retry

**Decision:** Every fast-dispatch invocation classifies outcomes into three non-overlapping states:
1. **`OK`**: All validations passed, kernel submitted cleanly, atomic counters incremented (`selection_hits`, `launch_count`), returns output tensor (or `None` for matmul/conv templates).
2. **`PRE_SUBMIT_FALLBACK`**: Wrong arg/scalar count, scalar domain mismatch, non-exact tensor subclass, cache miss, version mismatch, active `prepared()` capture, tracing active (`trace.enabled()` / `tuning.tracing()`), CUDA graph capture active, any tensor device/dtype/layout/bounds/alignment/aliasing check failure, overlapping 1D output bounding box needing periodic strided-view proof, or bridge returning `STALE_HANDLE_ERROR` (`2`). For non-workspace paths and pre-allocated self-resetting workspaces, zero GPU work is enqueued before fallback. For workspace-bearing paths that allocate/zero a throwaway per-launch internal workspace before handle resolution (`F03`), internal allocator/memset work may be queued on the launch stream under PyTorch caching-allocator lifetime management, while the mandatory guarantee is **zero duplicate user-operation execution or user-visible effects** (and such paths conservatively delegate to Python until an explicit workspace contract is established). Evicts stale entry (if stale handle) and delegates to Python to cold-compile/re-prepare or raise the exact `LaunchContractError` / `BridgeError`.
3. **`EXEC_ERROR`** (post-submission or driver/bridge failure): Any non-zero return from `stage5_launch` or any non-`STALE_HANDLE_ERROR` non-zero return from `bridge_launch_prepared*`. Immediately sets `RuntimeError` / `BridgeError` and returns `nullptr` — **never retries through Python**.

### 5. Observability, Version Invalidation, and Free-Threaded Concurrency

**Decision:**
- **Global tracing flag:** Expose a single `std::atomic<uint32_t>` active-tracing counter inside `_fast_dispatch` toggled by `runtime/trace.py` and `inductor/tuning.py` tracing scopes (single relaxed atomic load on the hot path; zero Python callback overhead when tracing is off, exact event parity when tracing is on).
- **Version synchronization & `AutotunedKernel.last` (`F02`):** Each `ResolvedContract` carries `expected_version` plus an integer `winner_id` indexing `AutotunedKernel`'s own winner list (zero `PyObject*` winner pointers in C++ and zero reference cycles). `AutotunedKernel` exposes `last` via property reading the dispatcher's atomic `last_winner_id`, reads `selection_hits` / `launch_count` by combining Python and C++ atomic counters, and calls `dispatcher.invalidate(new_version)` under `self._lock` whenever `_selection_version` advances, `policy` changes, or `_selections` mutates. Publication is generation-checked under `std::unique_lock` so stale entries can never be published after invalidation.
- **Concurrency:** `DispatchImpl` protects its bounded table (`entries` + single-entry fast slot for static kernels) with `std::shared_mutex` (shared lock on read to clone `std::shared_ptr<ResolvedContract>`, unique lock on insert/evict/invalidate), keeping all read-side work lock-free once `contract` is cloned, and using `std::atomic` for `version` (acquire/release) and counters (relaxed) plus stack-local error/argument buffers. Must be stress-tested under `PYTHON_GIL=0` with concurrent multi-thread launches + concurrent evictions + concurrent version invalidations.

### 6. Checkpoint 2 & 3 Family Integration Details

- **Checkpoint 2 (Bridged reductions, Scan, Sort):**
  - `BridgedKernel` / `FusedKernel` / `ComposedKernel`: call `bridge_launch_prepared` directly. For `requires_workspace=True` (e.g., `HypercubeLastArrival` / `SplitScan`), either allocate/bind the PyTorch workspace tensor in Python (when workspace allocation is needed) or bind a validated non-aliasing caller/cached workspace through a dedicated workspace-aware contract entry; `SplitScan` with per-launch zeroed status buffer can allocate/zero cleanly or delegate if non-trivial, preserving zero stale counter reuse across streams and captured graphs.
  - `ScanKernel` / `SortKernel`: attach the same `FastDispatcher` using `bridge_launch_prepared_scan` / `bridge_launch_prepared_sort` (passing precomputed `(outer, extent)` from the geometry contract plus `packed` scalars).
- **Checkpoint 3 (Matmul & Conv templates + `44m`):**
  - `matmul_runtime` (`run_standalone`, `run_fused`) and `conv_runtime` (`run_standalone`, `run_fused`): use a specialized contract entry in `_fast_dispatch` keyed by `(shapes, strides, dtypes, alignments, epilogue_alias_sig)` (bounded table, zero user tensor refs) that checks non-zero `M/N/K/B` (bailing pre-submission on `0` extents or non-capture-safe layouts needing copyback), verifies exact tensor metadata/alignment/alias signature in C++, binds lazy split-K workspace pointers when `partials_bytes > 0` (from per-stream/per-device workspace cache without touching Python dicts on non-split-K hits!), and invokes `bridge_launch_prepared_matmul` / `bridge_launch_prepared_conv` directly.
  - Re-evaluate bead `44m`: run the 8-layer async fused matmul block (`B=256`, `B=1024`, RTX 3080 & RTX 3090, non-CUDA-graph and CUDA-graph modes) plus the 11-shape matmul matrix and decide whether default non-CUDA-graph matmul policy should change now that dispatch overhead is ~15–20 µs instead of ~110 µs.

## Risks / Trade-offs

- **[PyTorch C++ ABI drift on future PyTorch upgrades]** → All private PyTorch headers (`THPVariable`, `DeviceGuardImplInterface`) are isolated in `torch_interop.h` with explicit `TORCH_VERSION_MAJOR/MINOR` compile-time guards, and `_fast_dispatch` degrades cleanly to pure Python if the optional `.so` is absent or explicitly disabled via `CUBECL_TORCH_FAST_DISPATCH=0` (diagnostic kill-switch for A/B benchmarking and debugging).
- **[Build environment / Docker compatibility]** → `_fast_dispatch` requires only `g++` + `.venv`'s `torch/include` and zero CUDA toolkit headers. Update `cubecl_torch/native/build.sh` and cloud Dockerfiles (`cubecl_torch/testing/cloud/`) to ensure `g++` is available and `_fast_dispatch` is built and verified on cloud runs.
- **[Free-threaded race during concurrent invalidation / eviction / handle release]** → `std::shared_ptr<ResolvedContract>` keeps the internal metadata tensor and function pointers alive across the full duration of an in-flight launch even if another thread evicts or invalidates the table entry; Rust's `PreparedTable` holds `Arc` across in-flight bridge launches; dedicated 4-thread concurrent launch + invalidation + eviction stress tests under `PYTHON_GIL=0` gate every checkpoint.
- **[Hidden divergence from Python contract or error messages]** → All negative/invalid calls bail pre-submission to Python so exact `LaunchContractError`/`BridgeError` messages are preserved, and differential parity tests assert identical pass/fail behavior across both `CUBECL_TORCH_FAST_DISPATCH=1` and `CUBECL_TORCH_FAST_DISPATCH=0`.
- **[Frontend overhead target (~1–3 µs) is hardware/driver-dependent]** → Treat 1–3 µs as an empirical investigation target (already validated at `-3.5 to -3.8 µs` *below* raw Python `ctypes` FFI on RTX 3080 in the probe), and verify actual numbers on both RTX 3080 and RTX 3090 across single-thread, 4-thread, async multi-layer, CUDA graph, and training-step workloads.

## Migration Plan

1. **Checkpoint 1:** Land `cubecl_torch/native/fast_dispatch/` + `build.sh` integration + `CUBECL_TORCH_FAST_DISPATCH` kill-switch + `LoadedKernel` / `CompiledKernel` / `AutotunedKernel` integration + full Checkpoint 1 contract/concurrency/capture/benchmark gates + fresh review + commit.
2. **Checkpoint 2:** Add bridged/fused/composed reductions + `ScanKernel` + `SortKernel` fast dispatch + workspace & stale-handle recovery tests + dual-GPU benchmarks + fresh review + commit.
3. **Checkpoint 3:** Add `matmul_runtime` + `conv_runtime` fast dispatch + async/training/scoreboard/CUDA-graph qualification + bead `44m` policy re-evaluation + live docs/memory updates + fresh review + commit.
4. **Rollback:** Setting `CUBECL_TORCH_FAST_DISPATCH=0` reverts every kernel family cleanly to the existing Python dispatch path with zero codegen or cache invalidation impact.
