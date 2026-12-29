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
- **Choice:** Add `stage5_write_words(uint64_t dst, const uint64_t *words, size_t count, void *stream, char *error, size_t cap)` to `cubecl_torch/native/launcher.c` using embedded minimal PTX (`.version 7.0`, `.target sm_70`, `.address_size 64`) that copies up to 256 `u64` words per launch from a 2048-byte by-value `.param .align 8 .b8 words[2048]` block into `dst`.
- **Context-cache lifetime & exhaustion:** Cache loaded `(CUcontext, CUmodule, CUfunction)` entries in a `pthread_mutex_t`-protected dynamically grown array (initial capacity 8, doubling on growth; process-lifetime modules matching `stage0_load`'s existing contract so captured graphs always outlive Python wrappers). Because the table grows dynamically rather than hitting a fixed cap, exhaustion occurs only on host `realloc` OOM, which returns a clean error without modifying existing entries.
- **Rationale:** Matches `cubecl-cuda`'s `WordWriter` mechanism directly: zero host pointers dereferenced by GPU, zero `cudaMemcpyAsync`, zero `cudaEvent`, zero `libnvrtc` dependency in `runtime/`, and zero new runtime layer coupling (keeps `test_layers.py` clean). `cuModuleLoadData` inside PyTorch's thread-local capture stream has been verified (`rc = 0` on CUDA 13.0).
- **Alternatives considered:**
  - *Calling `WordWriter` through `native/bridge`:* Couples `runtime/launch.py` to the heavy Rust bridge library (`libcubecl_torch_bridge.so`) and CubeCL server initialization even for pure native/custom-op launches.
  - *Reusing cached `_metadata` tensors during capture:* Unsafe — cross-stream `wait_event` fails during capture, `record_stream` across capture/global pools is invalid, and FIFO cache eviction (`MAX_METADATA_CACHE = 64`) or `LoadedKernel` GC would cause use-after-free during subsequent graph replays.

### Decision 2: Explicit storage ownership & capture-pool metadata allocation (`launch.py` & `bridge/ffi.py`)
- **Storage ownership contract (F01):**
  - *Capture-pool allocations* (native `meta` buffers, bridged `CallerAllocator` metadata/workspaces, intermediate tensors allocated inside capture): drawn from the active capture's private memory pool via `torch.empty` / `torch.zeros`, strictly stream-ordered within the graph, and **never** inserted into persistent non-capturing caches (`_metadata`).
  - *External inputs, outputs, and mutable state*: under **manual capture** (`with torch.cuda.graph(g):`), the caller retains ownership of external buffer lifetime, stable addresses, and cross-stream dependencies (matching raw PyTorch ops); under **automatic capture** (`mode="reduce-overhead"`), Inductor's `cudagraph_trees` manages static copies, pool checkpointing, and live output lifetime.
- **Choice (`LoadedKernel._enqueue` and `bridge/ffi.py::_launch`):**
  - Inside `LoadedKernel.__call__`, after switching to `self._device_index`, check `capturing = torch._C._cuda_isCurrentStreamCapturing()`.
  - Outside capture: execute the exact existing `_info_entry(key)` + `ready`/`wait_event` + `record_stream` fast path unchanged (zero overhead change).
  - Inside capture: if `grid == 0`, return immediately; otherwise compute `words = native.metadata_words(*key)`, allocate `meta = torch.empty(len(words), dtype=torch.uint64, device=self.device)` from the capture pool, enqueue `stage5_write_words` on `raw_stream`, and enqueue `stage5_launch` on `raw_stream`.
  - **Bridge `record_stream` audit:** Both `LoadedKernel._enqueue` and `bridge/ffi.py::_launch` skip `tensor.record_stream(stream)` while `stream` is capturing (even if `RECORD_STREAM=1` / `record_stream=True` is set), because capture-pool tensors are owned by the graph pool and external captured tensors must be retained by the caller/Inductor for graph lifetime rather than triggering cross-pool event recording during capture.
  - **Workspace arrival counters:** `bridge/candidates.py::allocate_workspace` zero-initializes `arrivals` via `torch.zeros` on the capture stream (recording a zero-fill node into the graph) AND CubeK's `HypercubeLastArrival` resets `arrivals[counter]` to `0` after merge (`reset_arrival_counter`); qualification explicitly tests `>= 10` repeated replays with overwritten inputs plus interleaved two-graph replay.
  - **Note on `LoadedKernel.prepared()`:** Refuse entry when `_capturing(self.device)` is true (`RuntimeError`) since `prepared()`/`batch()` is an offline timing harness.

### Decision 3: Three distinct cold boundaries & policy-preserving capture selection (F02)
Separate the three distinct cold paths explicitly:
1. **First Dynamo / AOTAutograd / Inductor compilation inside manual capture (`_compile`):**
   - **Refused upfront** before entering `compile_fx` or recording any graph nodes: if `torch.cuda.is_available() and torch.cuda.is_initialized()` and the active/input CUDA device stream is capturing, raise `RuntimeError("cannot compile a new graph inside an active CUDA graph capture; compile or warm up before capture")` so a caller never ends up with a partially recorded corrupted graph.
2. **Cold native/bridge kernel loading or JIT compilation on an already-compiled graph inside capture:**
   - Qualified explicitly for both native `LoadedKernel` (`stage0_load` / `cuModuleLoadData` verified `rc = 0` inside capture) and bridged CubeK kernels (`test_bridge.py::test_capture_and_replay[first_in_capture]`).
3. **Cold `TunedKernel` selection inside capture:**
   - Under Inductor `cudagraph_trees`, eager warmup runs before capture so `_fast_dispatch` is already populated.
   - Deterministic zero-tuning paths (`len(plans) == 1`, `read_write_deterministic`, `pure_rng_deterministic`, `indirect_reduction_deterministic`, `baseline`, `effect_bypass`) perform no benchmarking or host sync and run directly inside capture.
   - If a legacy `first_use` kernel reaches `self.select(...)` while `_capturing(self.device)` is true, bypass `self.select(...)` and pick the **numerical-policy-preserving fallback candidate** via a shared `_policy_fallback_plan(self.semantic, plans)` helper extracted directly from `TunedKernel.select()` (`shared_tree_compensated` when `plane_shared_reference512` is present or when `welford_fallback` is excluded for long float32 sums, else `welford_fallback(self.semantic, plans)`; raise `ValueError` if no qualified fallback exists in `plans`). Record a `tuning_bypass` event (`reason="cuda_graph_capture_without_warmup"`) and **do not** store it in `self._selections` or `self._fast_dispatch` so subsequent non-capturing calls still tune normally.

### Decision 4: RNG advancement boundary (F03)
- **Contract:** Raw explicit-seed/counter kernels (`load_seed` reading a fixed seed tensor or direct `LoadedKernel` RNG calls with an unchanging seed buffer) remain strictly deterministic across replays. RNG advancement across CUDA graph replays occurs at PyTorch's **generator/seed-production boundary** (`inductor_seeds` → CUDA Philox generator state node in the captured graph).
- **Qualification:** Test (1) differing replay outputs under `mode="reduce-overhead"`, (2) reseeding reproducibility (`torch.cuda.manual_seed`) and generator-state advancement parity against uncaptured same-backend execution where applicable, (3) multiple RNG ops (`rand`, `randn`, `randint64`) in one captured graph, (4) interleaved two-graph RNG replay, and (5) `F.dropout(..., training=True)` forward + backward under `mode="reduce-overhead"`.

### Decision 5: `compile_backend` `mode`, `options`, configured `reset()`, and manual vs automatic graceful fallback (F04)
- **Choice:** Extend `compile_backend(gm, inputs, *, ..., mode=None, options=None)` (preserving all existing keyword arguments and defaults):
  - Reject specifying both `mode` and `options` (`ValueError`, matching `torch.compile`).
  - Resolve `mode`: `None` / `"default"` → `{}`; `"reduce-overhead"` → `{"triton.cudagraphs": True}`; any other mode (e.g. `"max-autotune"`, `"max-autotune-no-cudagraphs"`, `"lite"`) → raise `UnsupportedPolicyContract`.
  - Resolve `options`: normalize `-` to `_`, validate against `torch._inductor.config`, accept supported CUDA-graph keys (`triton.cudagraphs`, `triton.cudagraph_trees`, `triton.cudagraph_skip_dynamic_graphs`, `triton.skip_cudagraph_warmup`, `triton.cudagraph_or_error`, `triton.cudagraph_dynamic_shape_warn_limit`, `triton.cudagraph_capture_sizes`) with type checks matching `_TorchCompileInductorWrapper.apply_options`; raise `ValueError` on unknown config keys and `UnsupportedPolicyContract` on unsupported Inductor optimization toggles (`max_autotune`, `combo_kernels`, `epilogue_fusion`, etc.).
  - Remove hardcoded `"triton.cudagraphs": False` from `_compile`'s `config_patches`; merge resolved CUDA-graph patches only when provided so `config.patch({"triton.cudagraphs": True})` also works while the default stays `False`.
- **Configured backend `reset()` semantics:**
  - Expose `compile_backend.reset = reset_cudagraphs` (calling `torch._inductor.cudagraph_trees.reset_cudagraph_trees()` when `torch._inductor.cudagraph_trees` is loaded).
  - Also provide `configure_backend(**kwargs)` returning a lightweight callable `ConfiguredBackend` wrapper with `__call__`, value equality (`__eq__`), and `.reset()` forwarding to `reset_cudagraphs()` so configured backends (`fallback="graceful"`, `tuning=...`, etc.) integrate cleanly with `_TorchCompileWrapper.reset()` on `torch._dynamo.reset()` (where bare `functools.partial` lacks `.reset`).
- **Automatic vs caller-owned manual capture under `fallback="graceful"` (F04):**
  - *Automatic capture (`mode="reduce-overhead"`):* `EagerFallbackOutputCode.post_compile` calls `BoxedBool.disable(cudagraphs)` so Inductor skips CUDA graph wrapping on eager inner-graph fallbacks; `RegionEagerWrapper` sits outside `compile_fx` and never wraps in a CUDA graph.
  - *Caller-owned manual capture (`with torch.cuda.graph(g):`):* `BoxedBool.disable` cannot exit an already-open caller capture context, and normal eager fallback eligibility does not imply capture compatibility. Both `EagerFallbackOutputCode.__call__` and `RegionEagerWrapper.__call__` conservatively check whether the active CUDA stream is capturing and raise an explicit `RuntimeError` refusing graceful eager fallback inside manual CUDA graph capture before executing potentially non-capturable eager code.

### Decision 6: Scoreboard and four-axis dual-GPU qualification
- **Choice:** Update `scoreboard/run_one.py::compile_kwargs()` to pass `mode="reduce-overhead"` through to `torch.compile(backend=cubecl_backend, ...)` when requested, retaining explicit deviation recording only for modes CubeCL genuinely does not support. Qualify on RTX 3080 and RTX 3090 against Inductor+Triton measuring four metrics separately:
  1. **Host dispatch overhead** (CPU wall time per step),
  2. **Steady-state latency** (GPU step time via CUDA events / CUPTI),
  3. **Capture cost** (warmup + graph-recording time),
  4. **Graph-private peak memory** (`max_memory_allocated` / `max_memory_reserved` delta under `reduce-overhead` vs default).
  Preserve the executable harness, raw JSON captures, and `README.md` under `cubecl_torch/testing/results/cuda-graph-capture/`.

## Risks / Trade-offs

- **[PTX param-array addressing portability across CUDA drivers]** → Verify `stage5_write_words` PTX directly with `ptxas`, `cuModuleLoadData`, and GPU readback tests covering 1 word, 256 words (exact chunk boundary), 257 words, and 600 words (multi-chunk) on both RTX 3080 and RTX 3090.
- **[`functools.partial(compile_backend, ...)` lacks `.reset` attribute for `_TorchCompileWrapper.reset()`]** → Provide a small helper or document `compile_backend.reset()` while also ensuring `torch._dynamo.reset()` resets `compile_backend` directly; test both direct `backend=compile_backend` and `partial(compile_backend, fallback="graceful")` across repeated `torch._dynamo.reset()` calls.
- **[CUPTI profiler interaction with CUDA graphs on CUDA 13.0]** → Verify `scoreboard/run_one.py`'s `kernel_census` (`ProfilerActivity.CUDA`) records `cuda_graph_launches > 0` cleanly without CUPTI teardown crashes on CUDA 13.0; if CUDA 13.0 exhibits any CUPTI lazy-reinit issue, mirror `_TorchCompileInductorWrapper`'s exact guard.
- **[Live `test_capture_refused` / `H-CAPTURE` contract replacement]** → Replace `test_capture_refused` and update `contract_inventory.{py,md}` cleanly so no stale refusal test remains and `test_contracts_runtime.py` + `test_contract_inventory.py` stay green.
