# Design

## Context

See `proposal.md` for motivation and scope.

Three structural facts shape the design:
1. **PyTorch Inductor's CUDA graph pipeline is backend-agnostic:** `torch._inductor.cudagraph_trees`, `cudagraph_utils`, `compile_fx`, and `get_first_incompatible_cudagraph_node` do not require Triton or `cuda_backend == "triton"`. Under `mode="reduce-overhead"`, `torch.compile`'s `_TorchCompileWrapper` forwards `mode="reduce-overhead"` (or `options={...}`) to custom backend callables and calls `backend.reset()` on `torch._dynamo.reset()`.
2. **The CubeCL/CubeK bridge is already capture-safe:** `sources/cubecl/crates/cubecl-cuda/src/compute/words.rs` (`WordWriter`) writes launch metadata to device memory via a by-value kernel parameter block (`__grid_constant__` 256-word chunks), avoiding host memory and cross-stream events, while `CallerAllocator` draws metadata/workspaces from PyTorch's caching allocator (automatically backed by the active graph's private memory pool during capture).
3. **Only the native `LoadedKernel` launcher, legacy `TunedKernel` cold-miss path, and `compile_backend` entry point block capture today:**
   - `cubecl_torch/runtime/launch.py:596` refuses capture (`NotImplementedError`), and `_info_entry`/`_enqueue` stage metadata via host memory (`torch.tensor(words, device=...)`), wait on cross-stream CUDA events, and borrow FIFO-evictable cached buffers (`MAX_METADATA_CACHE = 64`).
   - `cubecl_torch/inductor/backend.py:565` hardcodes `"triton.cudagraphs": False` and does not accept `mode` or `options`.
   - `cubecl_torch/inductor/tuning.py` runs GPU benchmarking/synchronization on cold `first_use` misses if invoked without prior warmup.

## Goals / Non-Goals

**Goals:**
- Make native `LoadedKernel` capture-safe across single-GPU and multi-GPU (`cuda:0`/`cuda:1`) contexts, metadata eviction, and wrapper GC, with **zero measurable host overhead regression** on non-capturing launches.
- Reuse CubeCL's proven `WordWriter` parameter-only metadata mechanism directly inside `cubecl_torch/native/launcher.c` without adding `sources/{cubecl,cubek}` edits or breaking `runtime/` layer independence.
- Support `mode="reduce-overhead"` and CUDA-graph `options` in `compile_backend` cleanly, including `compile_backend.reset()`, graceful fallback compatibility, static-input in-place mutations, and Philox RNG replay.
- Eliminate the `optimizer` scoreboard deviation (`4z8.10`) and qualify against Inductor+Triton on RTX 3080 and RTX 3090.

**Non-Goals:**
- Supporting `"max-autotune"`, `"max-autotune-no-cudagraphs"`, or template/combo-kernel modes (`4x9.14`, `4x9.15`) — those are rejected explicitly.
- Changing non-capturing launch behavior, default `triton.cudagraphs=False`, or any generated kernel PTX/CUDA (all 336 corpus manifest entries stay bit-identical).
- Allowing `LoadedKernel.prepared()`/`batch()` offline timing helpers inside capture.
- Modifying `sources/cubecl` or `sources/cubek` (already capture-ready).

## Decisions

### Decision 1: Parameter-only metadata writes in `launcher.c` (`stage5_write_words`)
- **Choice:** Add `stage5_write_words(uint64_t dst, const uint64_t *words, size_t count, void *stream, char *error, size_t cap)` to `cubecl_torch/native/launcher.c` using embedded minimal PTX (`.version 7.0`, `.target sm_70`, `.address_size 64`) that copies up to 256 `u64` words per launch from a 2048-byte by-value `.param .align 8 .b8 words[2048]` block into `dst`. Cache the loaded `(CUcontext, CUmodule, CUfunction)` tuple per CUDA context in a `pthread_mutex_t`-protected table (up to 64 contexts) so multi-GPU (`cuda:0`/`cuda:1`) and free-threaded 3.14t calls are completely safe.
- **Rationale:** Matches `cubecl-cuda`'s `WordWriter` mechanism directly: zero host pointers dereferenced by GPU, zero `cudaMemcpyAsync`, zero `cudaEvent`, zero `libnvrtc` dependency in `runtime/`, and zero new runtime layer coupling (keeps `test_layers.py` clean). `cuModuleLoadData` inside PyTorch's thread-local capture stream has been verified (`rc = 0` on CUDA 13.0).
- **Alternatives considered:**
  - *Calling `WordWriter` through `native/bridge`:* Couples `runtime/launch.py` to the heavy Rust bridge library (`libcubecl_torch_bridge.so`) and CubeCL server initialization even for pure native/custom-op launches.
  - *Reusing cached `_metadata` tensors during capture:* Unsafe — cross-stream `wait_event` fails during capture, `record_stream` across capture/global pools is invalid, and FIFO cache eviction (`MAX_METADATA_CACHE = 64`) or `LoadedKernel` GC would cause use-after-free during subsequent graph replays.

### Decision 2: Capture-pool metadata allocation in `LoadedKernel._enqueue`
- **Choice:** Inside `LoadedKernel.__call__`, after switching to `self._device_index`, check `capturing = torch._C._cuda_isCurrentStreamCapturing()`.
  - When `not capturing`: execute the exact existing `_info_entry(key)` + `ready`/`wait_event` + `record_stream` fast path unchanged.
  - When `capturing`: if `grid == 0`, return immediately; otherwise compute `words = native.metadata_words(*key)`, allocate `meta = torch.empty(len(words), dtype=torch.uint64, device=self.device)` directly from the active capture's private memory pool (never inserted into `_metadata`), enqueue `stage5_write_words(meta.data_ptr(), words, len(words), raw_stream, ...)` on `raw_stream`, and immediately enqueue `stage5_launch(..., (*pointers, meta.data_ptr()), ...)` on the same `raw_stream` (omitting `record_stream` calls since capture-pool allocations are stream-ordered and owned by the graph).
- **Rationale:** Guarantees that every captured graph node owns its metadata lifetime inside the graph's private memory pool with exact stream ordering, zero cross-pool leaks, and zero regression on non-capturing warm dispatch.
- **Note on `LoadedKernel.prepared()`:** Refuse entry when `_capturing(self.device)` is true (`RuntimeError`) since `prepared()`/`batch()` is an offline timing harness.

### Decision 3: Capture-safe fallback on cold `TunedKernel` misses
- **Choice:** Under Inductor `cudagraph_trees`, eager warmup runs before capture so `_fast_dispatch` is already populated. For manual capture without warmup, `skip_cudagraph_warmup=True`, or dynamic-shape misses during capture:
  - Deterministic zero-tuning paths (`len(plans) == 1`, `read_write_deterministic`, `pure_rng_deterministic`, `indirect_reduction_deterministic`, `baseline`, `effect_bypass`) do no benchmarking or host sync and execute normally inside capture.
  - If a legacy `first_use` kernel reaches `self.select(...)` while `_capturing(self.device)` is true, bypass `self.select(...)`, run the legal deterministic fallback plan (`self.baseline_plan` if in `plans`, else `plans[0]`), record a `tuning_bypass` diagnostic event (`reason="cuda_graph_capture_without_warmup"`), and **do not** store it in `self._selections` or `self._fast_dispatch` so later non-capturing calls can still tune normally.
- **Rationale:** Prevents crashes from `KernelBenchmarker` / `torch.cuda.synchronize()` / `compare().item()` inside capture without corrupting persistent tuning caches.
- **Alternative considered:** Raising an error on cold capture miss — breaks legitimate manual `with torch.cuda.graph(g): compiled(x)` patterns that mirror Triton's capture behavior.

### Decision 4: `compile_backend` `mode`, `options`, and `reset()` contract
- **Choice:** Extend `compile_backend(gm, inputs, *, ..., mode=None, options=None)` (preserving all existing keyword arguments and defaults):
  - Reject specifying both `mode` and `options` (`ValueError`, matching `torch.compile`).
  - Resolve `mode`: `None` / `"default"` → `{}`; `"reduce-overhead"` → `{"triton.cudagraphs": True}`; any other mode (e.g. `"max-autotune"`, `"max-autotune-no-cudagraphs"`, `"lite"`) → raise `UnsupportedPolicyContract`.
  - Resolve `options`: normalize `-` to `_`, validate against `torch._inductor.config`, accept supported CUDA-graph keys (`triton.cudagraphs`, `triton.cudagraph_trees`, `triton.cudagraph_skip_dynamic_graphs`, `triton.skip_cudagraph_warmup`, `triton.cudagraph_or_error`, `triton.cudagraph_dynamic_shape_warn_limit`, `triton.cudagraph_capture_sizes`) with type checks matching `_TorchCompileInductorWrapper.apply_options`; raise `ValueError` on unknown config keys and `UnsupportedPolicyContract` on unsupported Inductor optimization toggles (`max_autotune`, `combo_kernels`, `epilogue_fusion`, etc., when set to an unsupported value).
  - Remove hardcoded `"triton.cudagraphs": False` from `_compile`'s `config_patches`; merge resolved CUDA-graph patches only when provided so `config.patch({"triton.cudagraphs": True})` also works while the default stays `False`.
  - Expose `compile_backend.reset()` calling `torch._inductor.cudagraph_trees.reset_cudagraph_trees()` if `torch._inductor.cudagraph_trees` is loaded, matching `_TorchCompileInductorWrapper.reset()`.
- **Rationale:** Matches PyTorch's `_TorchCompileWrapper` / `_TorchCompileInductorWrapper` interface without silently accepting unsupported modes. Note that `fallback="graceful"` never swallows `UnsupportedPolicyContract` or `ValueError` (explicit policy violation contract in `graceful-fallback/spec.md`).

### Decision 5: Scoreboard and qualification
- **Choice:** Update `scoreboard/run_one.py::compile_kwargs()` to pass `mode="reduce-overhead"` through to `torch.compile(backend=cubecl_backend, ...)` when requested, retaining explicit deviation recording only for modes CubeCL genuinely does not support (e.g. `max-autotune`). Run the scoreboard `optimizer` workload (`newton_schulz_6`, `bias_rms`) and a dedicated dual-GPU capture/replay timing & accuracy harness comparing CubeCL vs Inductor+Triton on RTX 3080 and RTX 3090, preserving raw JSON captures and `README.md` under `cubecl_torch/testing/results/cuda-graph-capture/`.

## Risks / Trade-offs

- **[PTX param-array addressing portability across CUDA drivers]** → Verify `stage5_write_words` PTX directly with `ptxas`, `cuModuleLoadData`, and GPU readback tests covering 1 word, 256 words (exact chunk boundary), 257 words, and 600 words (multi-chunk) on both RTX 3080 and RTX 3090.
- **[`functools.partial(compile_backend, ...)` lacks `.reset` attribute for `_TorchCompileWrapper.reset()`]** → Provide a small helper or document `compile_backend.reset()` while also ensuring `torch._dynamo.reset()` resets `compile_backend` directly; test both direct `backend=compile_backend` and `partial(compile_backend, fallback="graceful")` across repeated `torch._dynamo.reset()` calls.
- **[CUPTI profiler interaction with CUDA graphs on CUDA 13.0]** → Verify `scoreboard/run_one.py`'s `kernel_census` (`ProfilerActivity.CUDA`) records `cuda_graph_launches > 0` cleanly without CUPTI teardown crashes on CUDA 13.0; if CUDA 13.0 exhibits any CUPTI lazy-reinit issue, mirror `_TorchCompileInductorWrapper`'s exact guard.
- **[Live `test_capture_refused` / `H-CAPTURE` contract replacement]** → Replace `test_capture_refused` and update `contract_inventory.{py,md}` cleanly so no stale refusal test remains and `test_contracts_runtime.py` + `test_contract_inventory.py` stay green.
