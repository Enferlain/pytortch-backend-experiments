# Draft write-up for tracel-ai/cubecl#1749: running CubeCL on borrowed device memory, streams, and allocators

> Status: **Draft for user review** (not posted upstream; `torch-runtime-bridge` task 5.1).
> Updated 2026-11-30: `tracel-ai/cubecl#1749` remains open (latest comment 2026-11-16 on CUDA/HIP
> zero-copy interop for `bed-reader`), and `tracel-ai/cubecl#2319` (`27d3348`) covers imported
> *host* memory (`cuMemHostRegister`), not external GPU device pointers.

## 1. Use case

We are building a `torch.compile` / Inductor GPU backend on CubeCL and CubeK (`cubecl_torch`) that
runs inside a PyTorch process on PyTorch-owned tensors and streams — zero-copy, with no host bounce,
and without a second device memory pool competing with PyTorch's caching allocator.

Exporting CubeCL handles to a caller works today, and `Bytes::from_shared` / `#2319` cover host
memory. What is still missing for zero-copy GPU interop (PyTorch, JAX, CuPy, DLPack consumers, or
`bed-reader`-style Rust+Python GPU extensions) is **borrowing the caller's device resources** while
keeping CubeCL's runtime, kernel compilation, CubeK routines, and autotuning intact.

Concretely, a PyTorch-hosted CubeCL launch must:
1. Read and write PyTorch-allocated GPU storage in place, without CubeCL pooling, moving, or freeing it.
2. Execute on PyTorch's current stream, ordered against PyTorch ops queued before and after it without host synchronization.
3. Allocate CubeCL's own temporary device memory (launch metadata, workspaces) from PyTorch's caching allocator so memory accounting, OOM recovery, and CUDA graph private pools see every byte.
4. Support caller-driven CUDA graph capture (`torch.cuda.graph`), including shapes first seen inside a capture.
5. Stay competitive with Triton's raw launch host overhead (~19–22 µs on Linux/WSL2) under a free-threaded Python interpreter.

## 2. The ordering problem (why external handles alone are not enough)

Discussions on `#1749` have focused on non-owning device handles (`Option A`), which solve memory
ownership but not **stream ordering**.

With CubeCL's default `std` channel transport (`DeviceHandle`), `Client::launch` enqueues a message
to CubeCL's server thread and returns *before* the CUDA driver launch (`cuLaunchKernel`) has been
issued on the stream. If the caller immediately queues a PyTorch kernel on that same stream, the
PyTorch kernel can enter the CUDA stream *ahead* of CubeCL's kernel, breaking same-stream ordering.

Calling `Client::flush()` after each launch restores ordering, but measured **~69.5–70.7 µs** per
launch in Rust on our RTX 3080 (WSL2), ~3.5× Triton's raw Python launch (~19.9 µs). Running server
calls synchronously on the calling thread (`DeviceHandle` with a reentrant mutex, chosen per device)
enqueues on the stream before `launch` returns at **~8.8–10.4 µs** in Rust and **~18.1–18.5 µs**
end-to-end from Python.

## 3. The four mechanisms (and platform counterparts)

We implemented four general, framework-agnostic mechanisms in our CubeCL fork (built and tested on
CUDA, designed against HIP, Metal, and wgpu's servers):

1. **Per-device transport selection (`cubecl-common` `device/handle/selected.rs`)**
   - `set_transport(device, Transport::CallingThread)` before a device's first service is created;
     default stays the existing channel transport.
   - Server calls run on the calling thread, so a launch is on its stream when `launch` returns.
   - Also fixes lazy `utilities()` initialization on the reentrant handle and switches collectives
     from a static build-time transport check to per-handle `blocks()`.
2. **Bound streams (`cubecl-server` `StreamPool::bind`, `Server::bind_stream[_with]`)**
   - Reserves a distinct `StreamId` range (`StreamId::BOUND_BASE`, top two bits set) so each bound
     caller stream gets a dedicated pool slot rather than aliasing through `id % max_streams`.
   - The backend wraps the caller's stream handle without owning or destroying it (`CudaStreamBackend::wrap_stream`), preserving CubeCL's cross-stream event bookkeeping.
   - Because the caller may drive CUDA graph capture on a bound stream without notifying CubeCL,
     launch metadata on bound streams cannot stage through pinned host memory (`cuMemAllocHost`
     fails during capture and a recorded H2D copy would dangle). On bound streams we write dynamic
     info words via a small parameter-carrying device kernel (`compute/words.rs`), and bypass the
     metadata cache while `cuStreamIsCapturing` is active.
   - Also: `CollectiveServer::prepare_connect_element` allocates the collective connect element
     lazily in `comm_init` rather than at context creation, avoiding `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`
     when a device is first touched inside a capture.
3. **Non-owning external device memory (`Server::register_external` / `unregister_external`)**
   - Resolves in `MemoryManagement` before pools (`EXTERNAL_POOL_POS`) and wraps the foreign handle
     in storage (`AllocationKind::External`) that is never pooled, relocated, or freed.
   - External entries carry failure taint (`Taint`), so launch failures on caller outputs are
     surfaced by `Client::check` rather than silently dropped.
   - Lifetime follows PyTorch operator semantics by default (no automatic `record_stream`; caller
     records cross-stream use, with opt-in recording available), and handle mappings can be cached by
     `(stream, address, size)`.
4. **Caller-supplied allocator (`StreamAllocator`, `Server::bind_stream_with`)**
   - Bound streams use `MemoryManagement` in `Dedicated` (unpooled) mode backed by a caller-supplied
     `allocate`/`deallocate` callback on that stream (`torch.cuda.caching_allocator_alloc` /
     `caching_allocator_delete`), so PyTorch's caching allocator and graph pools own all pooling and
     accounting for CubeCL's metadata and scratch buffers.

### Platform counterparts

| Mechanism | CUDA (implemented & tested) | HIP | Metal | wgpu |
| --- | --- | --- | --- | --- |
| **Per-device transport** | `CallingThread` above `CudaServer` | Same (server-agnostic) | Same (server-agnostic) | Same (`wasm` keeps reentrant transport) |
| **Bound streams** | `CudaStreamBackend::wrap_stream` over `CUstream`; parameter kernel for capture-safe metadata (`words.rs`) | `HipStreamBackend` wrapping `hipStream_t`; `hipModuleLaunchKernel` parameter kernel | `MultiStream` wrapping caller `MTLCommandQueue` (PyTorch MPS exposes `MPSStream`); `setBytes` argument buffers | Single queue per device already accepted via caller `WgpuSetup`; no external capture |
| **External memory** | `GpuStorage` `AllocationKind::External` over `CUdeviceptr` | Same over `hipDeviceptr_t` | Non-owning `MTLBuffer` handle behind the same registration API | Non-owning `wgpu::Buffer` handle behind the same registration API |
| **Caller allocator** | `GpuStorage::with_caller_allocator` (`AllocationKind::Caller`, `u64` ptr) | Same (`hipMalloc` replacement) | Backend-typed buffer allocator returning `MTLBuffer` | Backend-typed buffer allocator returning `wgpu::Buffer` |

## 4. Measurements (RTX 3080 & RTX 3090, WSL2, PyTorch 2.14.1+cu130, Python 3.14.5t)

From `cubecl_torch/testing/results/torch-runtime-bridge.md` (500 back-to-back launches of `y = x + 1`
over 1024 `f32` elements, interleaved in-process, median of 31 samples with IQR):

| Metric | Bridge (default) | Bridge (`record_stream=True`) | Triton raw launch | `torch.add(out=)` |
| --- | --- | --- | --- | --- |
| RTX 3080 warm host time | **18.5 µs** (17.5–22.2) | 22.4 µs (21.3–27.9) | 19.9 µs (19.1–25.9) | — |
| RTX 3090 warm host time | **18.1 µs** (17.6–18.7) | 21.1 µs (20.7–21.9) | 18.5 µs (18.2–19.0) | — |
| User instructions / launch (`perf stat`, 3080) | **58.6k–61.8k** | 62.4k–66.9k | 83.5k–87.2k | 34.3k–41.8k |

Verified functional contracts (`test_bridge.py` & `cubecl-cuda/tests/bound_streams.rs`):
- Same-stream and cross-stream ordering with PyTorch ops without host sync.
- Allocator pressure (`freed while queued`) both with caller `record_stream` and opt-in bridge recording.
- PyTorch allocator statistics account for 100% of bridge device allocations.
- CUDA graph capture and replay, including shapes first seen inside capture and subsequent eager use.
- Free-threaded 4-thread concurrency (one stream per thread, GIL off): correct outputs, though
  per-device mutex contention increases per-thread host time from ~18 µs to ~280–295 µs (follow-up:
  per-stream locking in `cubecl-server`).
- Note on recent CubeCL `main` (`#2317`, `a3d38ee`): the refactored `memory_management` with inline
  `SmallVec` `Taint` eliminates per-launch heap allocations on the success path and makes external
  handle integration even cleaner.
