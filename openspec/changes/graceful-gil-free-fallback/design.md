# Design

## Context

See [proposal.md](proposal.md) for motivation and scope. This design addresses bead `4z8.3` and
moves toward the target architecture in `docs/architecture.md`: reuse PyTorch Inductor's existing
mechanisms (`FallbackKernel`, per-device CPU dispatch, `DeviceCopy`, AOTAutograd `inner_compile`)
rather than building a parallel graph executor or smuggling operator implementations into fallback.

### Refreshed 2026-12-25 Strict 10-Workload Census Evidence

Built `cubecl_torch/native` at `HEAD` (`f19fa6504`, CubeCL `77de845e0`, CubeK `c11c732d5`) and ran
the strict inventory (`--paths cubecl --on-reject record`, preserving all existing strict admission
and rejection rules), plus per-phase forward/backward node-level boundary probes on RTX 3080
(`cuda:1`, `tuning="baseline"`):

| Workload | Dec 13 CubeCL regions | Dec 25 CubeCL regions | Dec 25 Generated Calls (ms) | Remaining Rejected Regions by Boundary | Node-Level Split Inside Rejected Regions |
| --- | --- | --- | --- | --- | --- |
| `krea2` | 3/7 | **7/7** | 76 (55.9 ms) | 0 | — |
| `moss_image` | 0/1 | **1/1** | 58 (12.8 ms) | 0 | — |
| `qwen_image21` | 0/1 | **1/1** | 72 (12.8 ms) | 0 | — |
| `wan22` | 4/8 | **6/8** | (6/6 CUDA ok; tuned OOM/slow on 3090, `zah.11`) | 2 CPU-only `check_graph` (`R03`/`R04`) | 0 CUDA nodes rejected |
| `optimizer` | 3/5 | **3/5** | 107 (4.2 ms) | 2 `check_graph` mutation (`4z8.9`) | — |
| `minimax_h3` | 2/4 | **2/4** | 40 (6.8 ms) | 2 `check_graph` mutation (`4z8.9`) | — |
| `sdxl` | 0/18 | **1/18** (`R10` hit bug `8q7`) | — | **15 `bwd_only`** (`4z8.7`), 2 `fwd+bwd` (`4z8.18`/`4z8.22`/`4z8.7`) | In 15 `bwd_only`: **252 fwd accepted / 0 rej**; bwd 224 acc / 40 rej |
| `kohaku_moss_ops` | 2/11 | **4/11** | 15 (3.8 ms) | 2 `bwd_only`, 2 `fwd_only`, 3 `fwd+bwd` (`4z8.18`/`4z8.22`/`4z8.25`) | `R01`/`R04` fwd 11 acc / 0 rej; `R06`/`R10` bwd clean |
| `cosyvoice3` | 0/11 | **2/11** (5/14 baseline) | 237 (2.0 ms) | 3 CPU/mixed `check_graph`, 2 mutation, 1 `bwd_only`, 1 `fwd_only`, 2 `fwd+bwd` | `R11`/`R13`: **771 fwd acc / 106 rej**, **837 bwd acc / 103 rej** (`4z8.7`, `4z8.26`, `4x9.12`) |
| `anima` | 0/1 | **0/1** | 0 (0.0 ms) | 1 `fwd+bwd` (`4z8.18`, `4z8.22`) | `R01`: **32 fwd acc / 6 rej**, **63 bwd acc / 11 rej** |

Key takeaways shaping the two checkpoints:

1. **Checkpoint 1 (Option B)** immediately gives:
   - `wan22`: 100% CUDA coverage (6/6 CUDA regions on CubeCL + 2/2 CPU regions via Inductor CPU).
   - `sdxl`: rescues all **15 `bwd_only` forward graphs** (252 accepted fwd nodes) onto CubeCL.
   - `cosyvoice3`: unblocks all **3 CPU/mixed-device regions** (`R06`/`R10`/`R12`) + `R07` forward graph, and cleanly region-falls-back the 2 mutation regions.
   - `kohaku_moss_ops`: rescues 2 `bwd_only` forward graphs (`R01`/`R04`) and 2 `fwd_only` backward graphs (`R06`/`R10`).
   - `minimax_h3` / `optimizer`: cleanly region-falls-back the 2 mutation regions each while keeping the rest compiled.
2. **Checkpoint 2 (Option C)** directly targets the **exact 4 remaining pre-fusion node causes** inside `fwd+bwd` and `bwd_only` blocks:
   - `4z8.7` multi-dim reductions (`sdxl` 16 regions, `cosyvoice3` 4 regions) — cleanly identifiable pre-lowering.
   - `4z8.26` reflect-pad `Abs()` (`cosyvoice3` `R11`/`R13`) — cleanly identifiable pre-lowering before `prims.iota` decomposition.
   - `4x9.12` unsupported atomic/mutation store mode (`cosyvoice3` `R11` bwd, 3 nodes) — identifiable pre-lowering / bounded recovery.
   - `4z8.18` `Max()` & `4z8.22` positivity (`anima` `R01`, `sdxl` `R01`/`R05`, `kohaku_moss_ops` `R04`/`R05`/`R07`/`R09`) and `4z8.25` indirect-in-reduction (`kohaku_moss_ops` `R01`/`R06`/`R10`) — layout/lowering-dependent, solved by bounded origin-guided re-lowering.
3. **Census bug discovery (out of scope, tracked separately):** `sdxl` `R10` compiled for the first time and hit `LaunchContractError` because the runtime stride guard checked `stride[0]` on a size-1 dimension (`(1, 1280, 32, 32)`). Filed as bead `8q7`; it is a real runtime bug and must NEVER be swallowed by fallback.

## Goals / Non-Goals

**Goals:**
- Deliver Option C as the target layered architecture across two clean, verifiable checkpoints:
  - **Checkpoint 1 (Option B):** explicit `fallback` + independent `cpu_policy`, CPU/mixed-device Inductor dispatch, independent AOT `fw_gm`/`bw_gm`/`inference_gm` `OutputCode` fallback, Dynamo region fallback, strict exception boundary, structured 5-way provenance, and scoreboard integration.
  - **Checkpoint 2 (Option C):** targeted pre-lowering ATen `FallbackKernel` routing + bounded origin-guided re-lowering for remaining pre-fusion rejections, degrading cleanly to Checkpoint 1's inner-graph fallback when needed.
- Reuse PyTorch 2.14.1 Inductor's native mechanisms (`FallbackKernel`, `fallback_handler`, `disable_cpp_codegen`, `DeviceCopy`, `compile_fx(..., inner_compile=...)`, `OutputCode`) with minimal or zero overlay expansion.
- Keep `fallback="strict"` + `cpu_policy="strict"` 100% behavior-preserving for qualification, corpus manifests, `rejections="all"` inventory, and existing tests.

**Non-Goals:**
- Implementing any unsupported op, index expression, or mutation contract (`4z8.7/8/9/18/22/25/26`, `4x9.4/5/10/12`).
- Implementing a `cubecl-cpu` runtime backend (we only keep `cpu_policy` decoupled from `fallback` so `cubecl-cpu` can plug into Inductor's `"cpu"` device registration cleanly later).
- Runtime/execution-time retry of partially executed graphs.
- Fixing bead `8q7` (SDXL size-1 stride guard) or `zah.11` (Wan 2.2 first-use tuning batch size) inside this change.

## Decisions

### Decision 1: Explicit `fallback` and independent `cpu_policy` API

Add two explicit keyword parameters to `cubecl_torch.inductor.compile_backend` (and `cubecl_torch.inductor.__init__` re-export):

- `fallback: Literal["strict", "graceful"] = "strict"`
  - `"strict"` (default): fail fast on `UnsupportedCubeCL` (or collect all reasons when `rejections="all"`), preserving every existing test, manifest check, and qualification contract.
  - `"graceful"`: enable layered GIL-free fallback with structured provenance. Reject `fallback="graceful"` combined with `rejections="all"` (inventory scan mode is explicitly strict).
- `cpu_policy: Literal["strict", "auto", "aten", "cpp"] | None = None`
  - Default resolution when `None`: `"strict"` under `fallback="strict"`, `"auto"` under `fallback="graceful"`.
  - `"strict"`: preserves `admission.check_inputs`'s `"CUDA tensor inputs required"` check.
  - `"aten"`: patches Inductor `disable_cpp_codegen=True`, so PyTorch's built-in `fallback_node_due_to_unsupported_type` (`lowering.py:2860`) routes CPU ops to `ExternKernelSchedulerNode(FallbackKernel)` (ATen CPU eager) and cross-device copies to `DeviceCopy`, with zero C++ compilation and zero `openssl` dependency.
  - `"cpp"`: uses stock Inductor `CppScheduling` (`disable_cpp_codegen=False`) for CPU ops.
  - `"auto"`: selects `"cpp"` when the host C++ Inductor toolchain is usable (e.g., `shutil.which("openssl")` and compiler available; probe cached once) and otherwise `"aten"` (`disable_cpp_codegen=True`), ensuring GIL-free CPU execution works out of the box on machines without `openssl` (like this WSL environment).
  - Future backends (e.g., `"cubecl_cpu"` via `sources/cubecl/crates/cubecl-cpu` registered on `"cpu"`) slot into `cpu_policy` with zero changes to the fallback machinery.
- Optional `provenance: FallbackRecorder | None = None` (or thread-safe context/callback hook) so callers and `scoreboard/run_one.py` can collect structured 5-way provenance without relying on global mutable state.

**Rationale:** Decoupling `cpu_policy` from `fallback` ensures CPU execution is treated as legitimate multi-device dispatch (`cpu_execution`), not misclassified as a CUDA failure, and prevents hardcoding ATen CPU in a way that would block `cubecl-cpu` or stock `CppScheduling`.

### Decision 2: Strict recognized-capability exception taxonomy & Triton-free `TritonMissing` gate

Define a single helper `classify_fallback_exception(exc, gm) -> FallbackReason | None`:

1. Unwrap `InductorError` via `cause = getattr(exc, "inner_exception", exc)`.
2. **Never recover** (return `None`, propagate immediately):
   - `torch._dynamo.exc.RestartAnalysis`
   - `CubeCLBackendUnavailable` (missing native binary / unavailable GPU)
   - `MalformedDescriptor`, `LaunchContractError`
   - Any other exception (`RuntimeError`, `AssertionError`, `ValueError`, NVRTC/Rust errors, OOM, CUDA errors).
3. **Recover on `UnsupportedCubeCL`** (excluding internal `rejections.Stop` outside record mode).
4. **Recover on `TritonMissing` ONLY when genuinely Triton-free:**
   - Inspect `gm` with PyTorch's own `torch._inductor.compile_fx_ext._graph_contains_triton_kernel_wrappers(gm)` (checks `triton_kernel_wrapper_functional` / `triton_kernel_wrapper_mutation` and subgraphs). If any Triton kernel wrapper is present, return `None` (propagate `TritonMissing` / raise actionable error — eager execution cannot run `@triton.jit` without Triton).
   - Otherwise (e.g., `flex_attention` / `flex_attention_backward`, which we verified in `torch/_higher_order_ops/flex_attention.py:381,981` have pure-math `CompositeExplicitAutograd` `math_attention` paths, or Inductor Triton templates where ATen eager suffices), allow recovery and verify `triton` was never imported (`"triton" not in sys.modules` when guarded).

**Alternatives considered:** Catching broad `InductorError` or `Exception` (rejected: would silently mask real bugs like SDXL `8q7`'s `LaunchContractError` or broken native builds).

### Decision 3: Independent AOT `OutputCode` adapter, lazy backward lifetime, AOT cache, and saved-tensor layouts

Investigated directly in PyTorch 2.14.1 (`compile_fx.py`, `output_code.py`, `autograd_cache.py`, `runtime_wrappers.py`, `graph.py`, `utils.py`):

```
compile_backend(gm, inputs, fallback="graceful", cpu_policy=..., provenance=rec)
  |
  +-- [Region boundary] admission.check_graph(gm, inputs, allow_cpu=...)
  |     If UnsupportedCubeCL (e.g. 4z8.9 user-visible mutation, non-strided input):
  |       record(region_fallback) -> return _RegionEagerWrapper(gm.forward, rec)
  |
  +-- compile_fx(gm, inputs, inner_compile=_graceful_inner, config_patches=...)
        (PyTorch compile_fx.py:2943 wraps inner_compile with config.patch(config_patches),
         preserving config_patches across lazy bw_compiler!)
        |
        +-- fw_compiler / inference_compiler / bw_compiler
              calls _graceful_inner(sub_gm, example_inputs, **graph_kwargs)
                |
                +-- [Checkpoint 2] targeted pre-lowering + bounded origin re-lowering
                +-- compile_fx_inner(sub_gm, example_inputs, **graph_kwargs)
                |     If success -> return CompiledFxGraph (record inductor_extern / cpu_execution / node_fallback)
                |     If classified UnsupportedCubeCL / Triton-free TritonMissing:
                |       record(inner_graph_fallback, phase=fwd|bwd|inference)
                |       return EagerFallbackOutputCode(sub_gm, example_inputs, ...)
```

Concrete PyTorch 2.14.1 AOT contract findings baked into `EagerFallbackOutputCode(OutputCode)`:

1. **`OutputCode` protocol & boxed calling:**
   - Subclasses `torch._inductor.output_code.OutputCode` (so `SerializableAOTDispatchCompiler(OutputCode, ...)` and `autograd_cache.unwrap_output_code` recognize it).
   - Wraps `make_boxed_func(gm.forward)` (using `torch._inductor.compile_fx.make_boxed_func`, the exact boxed callable `_compile_fx_inner` line 983 returns for no-op backward graphs), setting `_boxed_call = True`.
   - Implements `set_triton_bundle(self, triton_bundle)` as a no-op.
2. **AOT cache & serialization safety (`autograd_cache.py:302,1440,1497-1555`):**
   - `compile_backend` keeps `"fx_graph_cache": False`, which causes `AOTAutogradCache` to bypass at `autograd_cache.py:302`.
   - Defense-in-depth if a caller enables `bundled_autograd_cache` or `fx_graph_cache`: `_fx_graph_cache_key` remains `None`, and `prepare_for_serialization()` explicitly raises `torch._functorch._aot_autograd.autograd_cache.BypassAOTAutogradCache("CubeCL eager fallback graph is not serializable")` (caught cleanly at `autograd_cache.py:1440`), guaranteeing fallback graphs never crash or poison caches.
3. **Lazy backward policy & provenance lifetime (`compile_fx.py:2943`, `runtime_wrappers.py:2860`):**
   - `compile_fx` decorates `inner_compile` with `config.patch(config_patches)(inner_compile)`, so `cuda_backend`, `disable_cpp_codegen`, and `_pre_fusion_custom_pass` remain active when `bw_compiler` runs lazily on the first `.backward()`.
   - `ContextVar`s entered during `compile_backend()` will have exited before lazy `.backward()`. Therefore `_graceful_inner` captures immutable policy settings (`fallback`, `cpu_policy`, `tuning`, `choices_class`, region metadata) and the thread-safe `FallbackRecorder` instance directly in its closure — never reading a `ContextVar` scoped to `compile_backend()`.
   - All writes to `FallbackRecorder` use a `threading.Lock` so concurrent free-threaded lazy backward compiles are race-free.
4. **Saved-tensor layout & stride compatibility (`graph.py:2108-2146`, `utils.py:3836`, `output_code.py:870`):**
   - `EagerFallbackOutputCode.post_compile(example_inputs, constants, graph_kwargs)` disables CUDA graphs via `BoxedBool.disable(graph_kwargs["cudagraphs"])` when present, and populates `output_strides` from `gm`'s output node `meta["val"]` if `TracingContext.output_strides` is active (matching `set_tracing_context_output_strides`).
   - **Critical AOT stride subtlety discovered:** In `graph.py:2108-2146`, Inductor calls `require_exact_strides(result, strides, allow_padding=allow_padding)` on every `fw_gm` output (including saved activations), where `allow_padding = (config.pad_outputs or not is_user_visible) and not is_input_for_as_strided`, and `config.layout_optimization` defaults to `True` on CUDA for static-shape conv graphs (`decide_layout_opt`).
   - While `CubeCLKernel` itself does not pad output strides (`config.pad_outputs = False`), `layout_optimization` can materialize channels-last (`NHWC`) strides on conv outputs unless constrained.
   - To guarantee `bw_gm.forward` never fails an `aten.view` stride assumption when `fw_gm` compiles on CubeCL and `bw_gm` falls back to eager (and vice versa):
     - Check whether `sub_gm`'s `placeholder` fake-tensor strides match runtime input strides on `EagerFallbackOutputCode` entry? Wait: we must NEVER silently clone mutated inputs without copying back, AND copying every saved tensor on every step would add overhead. Instead:
       1. For `fw_gm` under CubeCL: `CubeCLScheduling` already leaves `config.pad_outputs=False`; verify in tests whether `layout_optimization=True` on static conv + `view` in eager `bw_gm` ever mismatches `bw_gm` placeholder strides. If Inductor's `fw_gm` `require_exact_strides` enforces original strides on non-padded dense tensors (lines 2135-2145), `bw_gm.forward` receives exact strides; if `layout_optimization` alters a saved activation stride needed by an eager `bw_gm` view, guard/force `layout_optimization=False` or enforce exact saved-tensor strides when graceful fallback is active (tested explicitly in Checkpoint 1!).
       2. For `fw_gm` eager fallback -> `bw_gm` CubeCL: `fw_gm.forward` produces exact PyTorch eager strides matching AOTAutograd's fake-tensor metadata, which `CompiledFxGraph`'s own `align_inputs_from_check_idxs` handles natively.
5. **No execution-time retry:**
   - Neither `EagerFallbackOutputCode` nor `_RegionEagerWrapper` nor `AutotunedKernel.__call__` ever catches execution-time errors to replay a graph. Fallback decisions happen strictly during compilation/lowering.

### Decision 4: `admission.check_graph` / `check_inputs` boundary in graceful + CPU-enabled mode

- When `cpu_policy != "strict"`:
  - `admission.check_inputs` does NOT reject a graph solely because it has CPU tensor inputs (CPU-only or mixed CPU+CUDA).
  - CUDA tensor input checks (storage/extern dtype, strided layout, rank `<= MAX_RANK`, non-negative strides) apply only to CUDA tensors (and `pre_fusion` continues to validate every buffer actually read/written by a CUDA `SchedulerNode`, so extern-only or CPU-only tensors never falsely block a CUDA graph).
- User-visible mutation/alias (`4z8.9`, checked in `check_graph` before AOTAutograd) remains a recognized `UnsupportedCubeCL` refusal -> triggers `region_fallback` (`gm.forward`) in `fallback="graceful"`, preserving exact mutation/aliasing/autograd semantics without attempting unverified `4z8.9` codegen.
- `config.align_random_eager` / `config.numerics == "strict"` similarly remain recognized `UnsupportedCubeCL` -> `region_fallback`.

### Decision 5: Checkpoint 2 — Targeted pre-lowering + bounded origin-guided node-level recovery

Grounded directly in the 2026-12-25 census and our Inductor `GraphLowering` probes:

```
sub_gm (Core ATen FX graph inside _graceful_inner)
  |
  +-- Pass 1 (Targeted pre-lowering filter):
  |     Identify FX nodes whose op/signature is cleanly unsupported before lowering:
  |       * Multi-dim reductions (4z8.7): aten.sum/mean/amax/amin/prod with >1 non-collapsible
  |         reduction dims (covers SDXL 16 regions, CosyVoice 4 regions)
  |       * Reflect-pad / Abs-generating ops (4z8.26): aten.reflection_pad1d/2d/3d
  |         (prevents decomposition through prims.iota)
  |       * Unsupported special ops (4x9.4): aten.special_* / digamma / polygamma / ...
  |       * Unsupported RNG ops (4x9.5): aten.randn / randint when rng_policy="generated"
  |         (intercepted BEFORE decomposition into prims.inductor_random.default!)
  |       * Unsupported atomic/scatter store ops (4x9.12): e.g. unsupported scatter_reduce /
  |         index_put_ modes on unsupported dtypes or deterministic mode
  |     Route ONLY those matched FX nodes via Inductor's fallback_handler(op) -> ir.FallbackKernel
  |     (no blind replacement of neighboring supported pointwise ops!).
  |
  +-- Lower & run admission.pre_fusion(nodes):
  |     If all SchedulerNodes accepted -> proceed to fusion + CubeCL codegen!
  |
  +-- Pass 2 (Bounded origin-guided recovery, max_retries = 2):
        If pre_fusion rejects one or more SchedulerNodes (e.g. layout-dependent 4z8.18 Max(),
        4z8.22 divisor positivity, 4z8.25 indirect-in-reduction, >16 buffers, FP8-in-reduction):
          1. Inspect rejected SchedulerNode.node.origins (FX nodes in sub_gm).
          2. Select minimal fallbackable FX origin(s) per rejected SchedulerNode:
             - Exclude placeholder / output / pure view ops unless the view itself is the sole
               layout source (for view+consumer like dynamic slice Max(), mark the consuming
               compute op, e.g. add_6, so FallbackKernel executes ATen directly on the view!).
             - Verify every selected target is a fallback-capable OpOverload/HOP (NOT an
               Inductor-internal prim like prims.inductor_random or prims.iota with no ATen impl).
          3. If no new fallbackable FX nodes can be selected OR retry count > max_retries:
             -> Abort node-level recovery cleanly and drop to inner_graph_fallback
                (EagerFallbackOutputCode) with all reasons preserved!
          4. Otherwise add selected FX node names to the forced-fallback set and re-run
             GraphLowering cleanly from an unmodified copy of sub_gm.
```

**How `GraphLowering` routes forced-fallback FX nodes (mechanism check):**
- In `torch/_inductor/graph.py:2002-2014`, `GraphLowering.run_node` ALREADY calls `fallback_handler(n.target, add_to_fallback_set=False)(*args, **kwargs)` whenever `fallback_node_due_to_unsupported_type(n)` or `should_fallback_by_default(n)` returns `True`!
- Wrapping `should_fallback_by_default` (or scoped monkeypatch / thin hook in `overlay.py` only if needed — prefer a clean, thread-local `ContextVar`-scoped predicate on `GraphLowering` or `fallback_node_due_to_unsupported_type` so no global state leaks across threads in 3.14t!) reuses Inductor's exact `FallbackKernel` path without re-implementing IR wrapping, stride realization, or extern scheduling.
- **Pre-decomposition ops (`randn`, `reflection_pad`):** PyTorch's `compile_fx` runs `decompositions = get_decomp_fn()` inside `aot_autograd` BEFORE `GraphLowering`. If `aten.randn` or `aten.reflection_pad1d` is already decomposed in `sub_gm` (because `compile_fx`'s `select_decomp_table` ran during AOTAutograd), then:
  - For RNG: check whether `fallback_random=True` (already a stock Inductor config flag used by `rng_policy="aten_extern"`) or selective `get_decomp_fn` exclusion keeps `aten.randn` intact while leaving supported `aten.rand` on CubeCL.
  - For `reflection_pad`: check in Checkpoint 2's initial probe whether `reflection_pad1d` is decomposed in `select_decomp_table` or in `lowering.py`; if in `select_decomp_table`, exclude it from `get_decomp_fn` when `fallback="graceful"` (so `sub_gm` retains `aten.reflection_pad1d` for `FallbackKernel`!).

### Decision 6: Structured 5-way provenance and scoreboard observability

Define a lightweight immutable record + thread-safe `FallbackRecorder`:

- **Five explicit categories:**
  1. `inductor_extern`: pre-existing Inductor `ExternKernelSchedulerNode`s (cuBLAS, cuDNN, FlashAttention, Inductor-native fallbacks like `aten.sort`, `RandomSeeds`) — counted from `pre_fusion` nodes that were NOT triggered by CubeCL fallback or CPU dispatch.
  2. `cpu_execution`: CPU-device `FallbackKernel` / `CppScheduling` nodes and `DeviceCopy` nodes dispatched via `cpu_policy` (not a CUDA CubeCL fallback).
  3. `node_fallback`: `ExternKernelSchedulerNode(FallbackKernel)` nodes injected by Checkpoint 2's CubeCL pre-lowering or origin-guided recovery, tagged with `{region, phase, fx_node, target_op, reason, recovery_pass}`.
  4. `inner_graph_fallback`: `EagerFallbackOutputCode` fallback for an AOT `fw_gm` / `bw_gm` / `inference_gm`, tagged with `{region, phase, reasons, node_count}`.
  5. `region_fallback`: `_RegionEagerWrapper` fallback for a Dynamo `gm`, tagged with `{region, reasons}`.
- **Scoreboard integration (`scoreboard/run_one.py`, `run_all.py`, `report.py`):**
  - Extend `--on-reject` choices from `("fail", "record")` to `("fail", "record", "fallback")`:
    - `fail` and `record` remain 100% strict (`fallback="strict"`, `cpu_policy="strict"`).
    - `fallback` compiles with `fallback="graceful"` and passes a `FallbackRecorder`.
  - Wrap `inner_graph_fallback` and `region_fallback` invocations in lightweight `torch.cuda.nvtx.range` / host `perf_counter` accumulators (enabled only when profiling/recording) and tag `node_fallback` extern kernel names in the wrapper metadata so `scoreboard/run_one.py` can report:
    - per-category counts, reasons, and fallback targets,
    - host wall time spent in `inner_graph_fallback` / `region_fallback` wrappers,
    - GPU kernel time separated by `cubecl`, `vendor_library`, `attention`, `fallback` (attributed via NVTX/profiler stack or fallback scope), and `aten_other` (genuine outside-region eager / non-fallback ATen),
    - and NEVER count any fallback category as CubeCL coverage.

## Risks / Trade-offs

- **[Risk] Saved-tensor stride mismatch between CubeCL `fw_gm` and eager `bw_gm` under `layout_optimization=True`** → Explicitly test static conv + `view` / non-contiguous saved tensors across CubeCL-fwd / eager-bwd and eager-fwd / CubeCL-bwd in Checkpoint 1; disable `layout_optimization` or constrain saved-tensor strides if Inductor alters saved activation strides for eager consumers.
- **[Risk] Re-lowering overhead in Checkpoint 2 when a large graph hits multiple layout-dependent rejections** → Cap origin-guided re-lowering strictly (`max_retries = 2`), batch all rejected `SchedulerNode`s in a single `pre_fusion` scan per retry (never one-node-at-a-time), and handle the high-frequency ops (`4z8.7`, `4z8.26`, `4x9.4`, `4x9.5`) in Pass 1 before lowering so most graphs take 0 retries.
- **[Risk] `FallbackKernel` cannot handle Inductor-internal prims (`prims.inductor_random`, `prims.iota`) or un-fallbackable HOPs** → Check fallbackability before retrying; prevent unnecessary decomposition of known unsupported ops (`randn`, `reflection_pad`) at `get_decomp_fn` where clean, and always degrade deterministically to `inner_graph_fallback` if an origin is non-fallbackable.
- **[Risk] Free-threaded races on `ContextVar` / global hooks during concurrent compiles or lazy backward** → Scope all per-compile state in `inner_compile` closures and thread-local `ContextVar`s (never mutating global Inductor registries per call), and guard `FallbackRecorder` mutations with `threading.Lock`.
- **[Risk] Fallback masking real regressions in tests or qualification** → Default `fallback="strict"` everywhere in `compile_backend` and the pytest/qualification/manifest harnesses; add explicit negative tests asserting `CubeCLBackendUnavailable`, `MalformedDescriptor`, `LaunchContractError`, and `RuntimeError` propagate even in `fallback="graceful"`.

## Migration Plan

Two self-contained checkpoints inside this change (following `openspec-apply-checkpoints` — review & commit per checkpoint):

1. **Checkpoint 1 (Option B):** Implement `fallback` + independent `cpu_policy`, `classify_fallback_exception` (incl. Triton-free `TritonMissing` gate), `EagerFallbackOutputCode` (AOT cache/lazy-bwd/saved-tensor safe), `_RegionEagerWrapper`, `FallbackRecorder` (5-way schema), and scoreboard `--on-reject fallback` + tests + qualification on `wan22`, `sdxl`, `cosyvoice3`, `kohaku_moss_ops`, `minimax_h3`, `optimizer`.
2. **Checkpoint 2 (Option C):** Implement targeted pre-lowering fallback + bounded origin-guided `FallbackKernel` recovery (`node_fallback`), verify on synthetic + real census patterns (`4z8.7`, `4z8.18`, `4z8.22`, `4z8.25`, `4z8.26`, `4x9.4`, `4x9.5`), re-measure scoreboard coverage vs Checkpoint 1 & strict baseline, and update live docs (`docs/architecture.md`, `cubecl_torch/README.md`, `coverage_inventory.{py,md}`).
