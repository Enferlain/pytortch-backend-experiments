# Proposal

## Why

Warm per-launch host dispatch in `cubecl_torch` currently spends ~42–110 µs of Python overhead per kernel call across `AutotunedKernel`, `LoadedKernel._validate_core`, `CompiledKernel._launch_check`, prepared-handle caches, `torch.cuda.current_stream()`, and `ctypes` marshaling into `libcubecl_torch_launcher.so` and `libcubecl_torch_bridge.so` (bead `eza`). This leaves single-kernel `torch.compile` end-to-end latency ~60–95 µs behind Inductor+Triton's PEP 590 vectorcall C++ launcher (`_FastCudaLauncher`), slows multi-kernel asynchronous execution by >2×, and blocks re-evaluating the non-CUDA-graph default matmul selection policy in bead `44m`.

An empirical RTX 3080 probe (`_eza_probe`, free-threaded CPython 3.14t, `GIL enabled=False`) verified that a thin PEP 590 vectorcall C++ extension consuming immutable pre-resolved execution contracts cuts warm wrapper latency from **62.48 → 11.09 µs (5.64×)** on static pointwise (`add_f32_static`, E2E **177.69 → 83.51 µs** vs Triton **101.27 µs**), from **89.90 → 16.07 µs (5.59×)** on repeated-dynamic composed reductions (`ln_welford_f32_dynamic_repeated`, E2E **210.84 → 143.49 µs** vs Triton **128.00 µs**), and cuts an 8-layer asynchronous multi-kernel graph from **438.85 → 206.55 µs (2.12×)** while preserving 100% of the unified launch safety contract, CUDA graph capture/replay, stale-handle recovery, and 4-thread GIL-off concurrency.

## What Changes

Introduce a thin, PyTorch-specific PEP 590 vectorcall C++ extension (`_fast_dispatch`, built in `cubecl_torch/native/build.sh` with `Py_MOD_GIL_NOT_USED` and isolated PyTorch interop) that executes steady-state warm kernel launches (static and repeated dynamic geometries) directly against `libcubecl_torch_launcher.so` and `libcubecl_torch_bridge.so` using immutable resolved execution contracts precomputed by Python, rolled out across three checkpoints:

1. **Checkpoint 1 — Native vectorcall foundation, `LoadedKernel` and `AutotunedKernel`:**
   - Build `_fast_dispatch` with an isolated pinned-PyTorch interop adapter (`THPVariable_CheckExact`/`THPVariable_Unpack`, device-agnostic `DeviceGuardImplInterface` stream/device/`recordDataPtrOnStream`, dynamic `cuStreamIsCapturing`).
   - Support immutable resolved execution contracts for native PTX (`LoadedKernel` / `CompiledKernel` / `AutotunedKernel`) including static shapes, repeated dynamic geometries, operand-scalar updates, and verified vector/final alignment proofs.
   - Enforce exact per-invocation tensor/scalar/bounds/alignment/aliasing checks, strict 3-way status (`OK`, guaranteed-pre-submission `FALLBACK`, and non-retried `EXEC_ERROR`), metadata readiness (`entry.complete`) and internal metadata `recordStream`, zero retained user tensor references, and versioned selection invalidation.
2. **Checkpoint 2 — Prepared bridged/fused/composed reductions, `ScanKernel` and `SortKernel`:**
   - Extend `_fast_dispatch` to launch `BridgedKernel`, `FusedKernel`, `ComposedKernel`, `ScanKernel`, and `SortKernel` directly via `bridge_launch_prepared`, `bridge_launch_prepared_scan`, and `bridge_launch_prepared_sort` (including workspace-bearing prepared paths and guaranteed-pre-enqueue `STALE_HANDLE_ERROR` invalidation + single fallback).
3. **Checkpoint 3 — `matmul_runtime`, `conv_runtime`, and `44m` re-evaluation:**
   - Extend `_fast_dispatch` to standalone and fused-epilogue `matmul_runtime` and `conv_runtime` warm hits (`bridge_launch_prepared_matmul`, `bridge_launch_prepared_conv`, including lazy split-K workspace binding and alias/alignment signatures).
   - Re-evaluate bead `44m` (non-CUDA-graph default matmul policy on async multi-layer workloads) with the reduced dispatch overhead and record complete single/multi-thread, async, CUDA graph, and training-step measurements.

### Non-Goals

- **No unseen dynamic-shape miss optimization** (cold-geometry `AutotunedKernel` legality/signature/key hashing and `ComposedKernel` prepare path; tracked separately as bead `lm1`).
- **No porting of symbolic validation, injectivity proofs, or cold compilation into C++:** Python continues to own symbolic rule evaluation, legality proofs, periodic strided-view aliasing proofs, cold compilation, capture-time allocation, tracing, and error formatting; unsupported contract forms stay on the Python path.
- **No GPU microkernel redesign, PTX/codegen changes, or CubeCL server mutex redesign** (4-thread CubeCL server contention remains tracked in `zah.3`).

## Capabilities

### New Capabilities

_(None — this change refines existing runtime, bridge, and Inductor dispatch contracts rather than introducing a separate standalone capability.)_

### Modified Capabilities

- `kernel-runtime`: Add native PEP 590 vectorcall fast-path dispatch over immutable resolved execution contracts with strict pre-submission fallback vs post-submission execution-error semantics, metadata readiness/lifetime/`recordStream` preservation, isolated pinned-PyTorch interop, and free-threaded concurrency qualification.
- `runtime-bridge`: Execute warm prepared bridged launches (plain/fused/composed reductions, scan, sort, matmul, convolution) directly through the native vectorcall boundary without `ctypes` marshaling while preserving pre-enqueue stale-handle recovery, workspace lifetimes, capture safety, and unified validation parity.
- `inductor-backend`: Integrate steady-state `AutotunedKernel`, `ScanKernel`, `SortKernel`, `matmul_runtime`, and `conv_runtime` hits (static and repeated dynamic geometries) with version-invalidated native vectorcall dispatch, and re-evaluate default matmul selection policy (`44m`) against asynchronous multi-layer execution.

## Impact

- **Native build (`cubecl_torch/native/`):** New C++ source and isolated PyTorch interop header compiled into `_fast_dispatch<EXT_SUFFIX>` by `cubecl_torch/native/build.sh` (requires `g++` and `.venv`'s `torch/include` + `libtorch_python`/`libtorch_cpu`/`libc10`; requires zero CUDA toolkit headers). Update cloud container Dockerfiles if needed so the extension builds cleanly in cloud qualification images.
- **Runtime & Inductor (`cubecl_torch/runtime/`, `cubecl_torch/inductor/`):** Fast-dispatch integration in `runtime/launch.py`, `runtime/bridge/`, `inductor/tuning.py`, `inductor/kernels.py`, `inductor/bridged.py`, `inductor/matmul_runtime.py`, and `inductor/conv_runtime.py`. Zero impact on `kernel-runtime` layer independence (only imports `torch`, never Inductor/Dynamo/compiler) and zero codegen/PTX/manifest changes.
- **Qualification & testing (`cubecl_torch/testing/`):** Extended `dispatch_benchmark.py`, dedicated contract-parity / pre-vs-post-submission error / metadata-eviction / free-threaded stress / CUDA graph tests, async multi-layer and training-step validation, and `44m` matmul policy re-evaluation.
