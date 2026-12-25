# Design

## Context

See [proposal.md](proposal.md) for motivation and scope. This design addresses bead `4z8.3` and
moves toward the target architecture in `docs/architecture.md`: reuse PyTorch Inductor's existing
mechanisms (`FallbackKernel`, per-device CPU dispatch, `DeviceCopy`, AOTAutograd `inner_compile`)
rather than building a parallel graph executor or smuggling operator implementations into fallback.

### Refreshed 2026-12-25 Strict 10-Workload Census Evidence

Built `cubecl_torch/native` at `HEAD` (`f19fa6504`, CubeCL `77de845e0`, CubeK `c11c732d5`). Evidence
is kept strictly separated across two measurement sets:

1. **Full strict scoreboard runs (`scoreboard/results/pre-fallback-census-2026-12-25/`, RTX 3090
   `cuda:0`, `tuning="first_use"`, `--on-reject record`):**
   - **8 workloads completed execution (`status=ok`, `GIL=off`):** `krea2` (`7/7` CubeCL, 76 calls /
     55.9 ms), `moss_image` (`1/1`, 58 calls / 12.8 ms), `qwen_image21` (`1/1`, 72 calls / 12.8 ms),
     `optimizer` (`3/5`, 107 calls / 4.2 ms), `minimax_h3` (`2/4`, 40 calls / 6.8 ms),
     `kohaku_moss_ops` (`4/11`, 15 calls / 3.8 ms), `cosyvoice3` (`2/11`, 237 calls / 2.0 ms),
     `anima` (`0/1`, 0 calls).
   - **1 runtime failure (`status=failed`):** `sdxl` compiled `R10` (1/18 CubeCL, 17 rejected, 3
     restarted) and failed at `first_step` with `LaunchContractError` on a size-1 dimension stride
     guard mismatch (`(1, 1280, 32, 32)`). Tracked separately as bead `8q7`; never a fallback case.
   - **1 terminated run:** `wan22` was terminated after ~20 min during `first_use` tuning due to the
     known `zah.11` tuning scratch-memory exhaustion on the display RTX 3090 (24.3 GiB).
2. **Baseline-only compilation & `fwd`/`bwd` boundary probes (RTX 3080 `cuda:1`,
   `tuning="baseline"`, `rejections="all"`, no `first_use` tuning):**
   - **`wan22`:** `6/8` regions compiled cleanly on CubeCL (`R00/R01/R02/R05/R06/R07`, 30 fwd + 65
     bwd accepted nodes, 0 CUDA nodes rejected); only `R03`/`R04` rejected (`CUDA tensor inputs
     required`, tiny `int64` `grid_sizes`). Note: `wan22` OOMed during step execution on the 20 GiB
     3080 after compilation completed, so this is compilation-boundary evidence, not completed
     execution.
   - **`sdxl`:** 15/17 rejected regions are `bwd_only` (`4z8.7`: 252 fwd accepted / 0 rej; bwd 224
     acc / 40 rej); 2/17 are `fwd+bwd` (`R01`, `R05`: `4z8.18`/`4z8.22`/`4z8.7`); `R10` compiled
     (170 fwd + 413 bwd accepted) and reproduced `8q7` at execution.
   - **`kohaku_moss_ops`:** 4/11 CubeCL; 7 rejected = 2 `bwd_only` (`R01`/`R04`: 11 fwd acc / 0
     rej), 2 `fwd_only` (`R06`/`R10`), 3 `fwd+bwd` (`R05`/`R07`/`R09`).
   - **`cosyvoice3`:** 5/14 CubeCL (baseline run); 9 rejected = 3 CPU/mixed `check_graph`, 2
     mutation `check_graph`, 1 `bwd_only` (`R07`: 20 fwd acc / 0 rej), 1 `fwd_only` (`R08`), 2
     `fwd+bwd` (`R11`/`R13`: 771 fwd acc / 106 rej; 837 bwd acc / 103 rej).
   - **`anima`:** `R01` `fwd+bwd` = 32 fwd acc / 6 rej, 63 bwd acc / 11 rej (`4z8.18`/`4z8.22`).

| Workload | Dec 13 CubeCL | Dec 25 Evidence Type | Dec 25 CubeCL Regions | Remaining Rejected Boundaries |
| --- | --- | --- | --- | --- |
| `krea2` | 3/7 | Completed 3090 run | **7/7** (76 calls, 55.9 ms) | 0 |
| `moss_image` | 0/1 | Completed 3090 run | **1/1** (58 calls, 12.8 ms) | 0 |
| `qwen_image21` | 0/1 | Completed 3090 run | **1/1** (72 calls, 12.8 ms) | 0 |
| `optimizer` | 3/5 | Completed 3090 run | **3/5** (107 calls, 4.2 ms) | 2 `check_graph` mutation (`4z8.9`) |
| `minimax_h3` | 2/4 | Completed 3090 run | **2/4** (40 calls, 6.8 ms) | 2 `check_graph` mutation (`4z8.9`) |
| `kohaku_moss_ops` | 2/11 | Completed 3090 + 3080 probe | **4/11** (15 calls, 3.8 ms) | 2 `bwd_only`, 2 `fwd_only`, 3 `fwd+bwd` (`4z8.18`/`22`/`25`) |
| `cosyvoice3` | 0/11 | Completed 3090 + 3080 probe | **2/11** (237 calls, 2.0 ms) | 3 CPU/mixed, 2 mutation, 1 `bwd_only`, 1 `fwd_only`, 2 `fwd+bwd` |
| `anima` | 0/1 | Completed 3090 + 3080 probe | **0/1** (0 calls) | 1 `fwd+bwd` (95/112 nodes accepted; `4z8.18`/`22`) |
| `sdxl` | 0/18 | 3090 failed (`8q7`) + 3080 probe | **1/18** (`R10` hit `8q7`) | 15 `bwd_only` (`4z8.7`), 2 `fwd+bwd` (`4z8.18`/`22`/`7`) |
| `wan22` | 4/8 | 3080 baseline compile probe only | **6/8** compiled (6/6 CUDA ok) | 2 CPU-only `check_graph` (`R03`/`R04`) |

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
  - `"auto"`: runs a one-time cached usability probe of Inductor C++ CPU compilation (actually compiling and running a minimal CPU graph with `disable_cpp_codegen=False` in an isolated check, never assuming `shutil.which("openssl")` or compiler binary presence suffices); selects `"cpp"` only when that probe succeeds with `GIL=False`, otherwise selects `"aten"` (`disable_cpp_codegen=True`).
  - Future backends (e.g., `"cubecl_cpu"` via `sources/cubecl/crates/cubecl-cpu` registered on `"cpu"`) slot into `cpu_policy` with zero changes to the fallback machinery.
- Optional `provenance: FallbackRecorder | None = None` (or thread-safe callback hook) so callers and `scoreboard/run_one.py` can collect structured 5-way provenance without relying on global mutable state.

**Rationale:** Decoupling `cpu_policy` from `fallback` ensures CPU execution is treated as legitimate multi-device dispatch (`cpu_execution`), not misclassified as a CUDA failure, and prevents hardcoding ATen CPU in a way that would block `cubecl-cpu` or stock `CppScheduling`.

### Decision 2: Separate exception eligibility from replacement-path eligibility

Recovery requires **two independent gates**, never a single exception catch:

1. **Gate A — Exception eligibility (`classify_recoverable_exception(exc) -> FallbackReason | None`):**
   - Unwrap `InductorError` via `cause = getattr(exc, "inner_exception", exc)`.
   - **Never recoverable** (propagate immediately):
     - Explicit execution policy violations and invalid configuration: invalid `tuning`/`split_policy`/`rng_policy`/`fallback`/`cpu_policy`, `fallback="graceful"` with `rejections="all"`, `config.align_random_eager`, or `config.numerics == "strict"` (explicit user-requested execution contracts raised as distinct non-recoverable `UnsupportedCubeCL` or `ValueError`, never silently downgraded!).
     - Control flow / environment / compiler / runtime bugs: `torch._dynamo.exc.RestartAnalysis`, `CubeCLBackendUnavailable`, `MalformedDescriptor`, `LaunchContractError`, NVRTC/Rust compiler failures, OOM, CUDA errors, `RuntimeError`, `AssertionError`, `ValueError`.
   - **Potentially recoverable:** recognized capability `UnsupportedCubeCL` (not a policy/config violation and not internal `rejections.Stop`), or `TritonMissing`.

2. **Gate B — Replacement-path eligibility (`verify_eager_replacement(gm) -> tuple[bool, str | None]`):**
   - Even when Gate A says the exception is potentially recoverable, we NEVER unconditionally wrap `gm.forward` in `EagerFallbackOutputCode` or `_RegionEagerWrapper`.
   - Inspect `gm.graph` (and recursively any nested `GraphModule` attributes referenced by `get_attr` / HOPs):
     - Reject any Triton kernel wrapper (`_graph_contains_triton_kernel_wrappers(gm)`: `triton_kernel_wrapper_functional`, `triton_kernel_wrapper_mutation`) or any callable from a `triton` module.
     - Reject any `HigherOrderOperator` not in an explicit verified Triton-free allowlist (`flex_attention`, `flex_attention_backward`, `auto_functionalized`, `auto_functionalized_v2`, `cond`, `while_loop`, `switch`, `invoke_subgraph` with recursively verified subgraphs).
     - Reject any Inductor-internal decomposed primitive (`prims.inductor_*` or `torch.ops.inductor.*`) unless explicitly verified to have a concrete, Triton-free eager implementation (and reject any `OpOverload` whose PyTorch dispatch table lacks a concrete eager/composite kernel).
   - If an inner AOT graph (`sub_gm`) fails Gate B:
     - Do NOT construct `EagerFallbackOutputCode(sub_gm)`.
     - During eager/forward compilation (before `compile_backend` returns), escalate to the outer Dynamo region `gm` ONLY if `gm` itself passes Gate B (e.g., before Inductor decompositions inserted non-eager prims); otherwise propagate the original failure.
     - During lazy backward compilation (when forward has already executed), region escalation is impossible, so propagate the failure cleanly.

**Alternatives considered:** Catching broad `InductorError` or checking only `_graph_contains_triton_kernel_wrappers` (rejected: would mask real bugs like SDXL `8q7`, silently violate explicit policy settings, or return a broken `EagerFallbackOutputCode` containing non-eager decomposed prims).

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
4. **Proactive saved-tensor layout contract (`graph.py:2108-2146`, `ir.py:4800`, `config.py:873-892,1619`):**
   - Forward (`fw_gm`) may already have compiled and executed before lazy backward (`bw_gm`) fallback is discovered. Therefore saved-tensor layout compatibility MUST be established proactively at forward compile time rather than relying on `TracingContext.output_strides` metadata or runtime copies.
   - Verified in PyTorch 2.14.1: Inductor alters output/saved-tensor strides relative to AOT fake tensors only through `layout_optimization` / `force_layout_optimization` (channels-last NHWC conversion), `comprehensive_padding` (`FlexibleLayout.should_pad_strides()`, which pads non-user-visible outputs when `allow_padding=True`), `pad_outputs`, and `strict_output_strides=False` (view stride-order relaxation).
   - In `fallback="graceful"`, `compile_backend` proactively patches:
     - `"layout_optimization": False`
     - `"force_layout_optimization": False`
     - `"comprehensive_padding": False`
     - `"pad_outputs": False`
     - `"keep_output_stride": True`
     - `"strict_output_strides": True`
   - This enforces exact AOT fake-tensor strides on every forward output and saved activation without arbitrary runtime copies, preserving mutation and alias semantics identically across both CubeCL-fwd/eager-bwd and eager-fwd/CubeCL-bwd boundaries.
   - `EagerFallbackOutputCode.post_compile(example_inputs, constants, graph_kwargs)` additionally disables CUDA graphs (`BoxedBool.disable(graph_kwargs["cudagraphs"])`) and populates `TracingContext.output_strides` from `gm` output fake tensors.
5. **No execution-time retry:**
   - Neither `EagerFallbackOutputCode` nor `_RegionEagerWrapper` nor `AutotunedKernel.__call__` ever catches execution-time errors to replay a graph. Fallback decisions happen strictly during compilation/lowering.

### Decision 4: `admission.check_graph` / `check_inputs` boundary in graceful + CPU-enabled mode

- When `cpu_policy != "strict"`:
  - `admission.check_inputs` does NOT reject a graph solely because it has CPU tensor inputs (CPU-only or mixed CPU+CUDA).
  - CUDA tensor input checks (storage/extern dtype, strided layout, rank `<= MAX_RANK`, non-negative strides) apply only to CUDA tensors (and `pre_fusion` continues to validate every buffer actually read/written by a CUDA `SchedulerNode`, so extern-only or CPU-only tensors never falsely block a CUDA graph).
- User-visible mutation/alias (`4z8.9`, checked in `check_graph` before AOTAutograd) remains a recognized `UnsupportedCubeCL` refusal -> triggers `region_fallback` (`gm.forward`) in `fallback="graceful"` (provided Gate B confirms `gm` has a valid eager replacement path), preserving exact mutation/aliasing/autograd semantics without attempting unverified `4z8.9` codegen.
- Explicit execution policy violations (`config.align_random_eager`, `config.numerics == "strict"`, invalid `rng_policy`) raise a non-recoverable policy error (never silently recovered in `fallback="graceful"`).

### Decision 5: Checkpoint 2 — Isolated, bounded node-level recovery (refined after Checkpoint 1 evidence)

Checkpoint 2's detailed op/origin rules remain subject to the end-to-end evidence collected from
Checkpoint 1, under these firm architectural constraints:

- **Targeted pre-lowering + bounded origin-guided re-lowering (`max_retries = 2`):** Pass 1 routes
  cleanly identifiable unsupported FX ops (e.g., `4z8.7` multi-dim reductions, `4z8.26` reflect pad,
  `4x9.4` special ops, `4x9.5` unsupported RNG, `4x9.12` unsupported atomic stores) via Inductor's
  `fallback_handler(op) -> ir.FallbackKernel`. Pass 2 uses rejected `SchedulerNode.node.origins` as
  evidence for layout-dependent (`4z8.18`, `4z8.22`) and indirect-reduction (`4z8.25`) rejections,
  selecting minimal fallbackable origins rather than blindly replacing unrelated inlined producers.
- **Strict per-attempt isolation:** Each re-lowering attempt runs on a fresh `copy.deepcopy(sub_gm)`
  with isolated compiler-local state (fresh `GraphLowering` / `V.graph`, isolated `ContextVar`
  forced-fallback set, no leaked scheduler records such as `_reference512_records`, guarded against
  speculative `ShapeEnv` guard pollution from failed attempts) and an isolated attempt provenance
  buffer.
- **Diagnostics vs accepted provenance vs execution records:** Failed recovery attempts are recorded
  ONLY as `recovery_attempts` diagnostics and NEVER committed to final accepted compilation
  provenance or execution fallback counts. Only the final accepted compilation's `inductor_extern`,
  `cpu_execution`, `node_fallback`, or `inner_graph_fallback` records commit to `FallbackRecorder`.
- **Gate B applies on degradation:** If an origin is non-fallbackable or `max_retries` is exhausted,
  degrade to `inner_graph_fallback` ONLY if `sub_gm` passes Gate B (`verify_eager_replacement`),
  else escalate to eligible outer `region_fallback` or propagate cleanly.

### Decision 6: Structured 5-way provenance and scoreboard observability

Define immutable compilation/execution records + thread-safe `FallbackRecorder`, cleanly separating
**attempted recovery diagnostics** (`recovery_attempts`) from **final accepted compilation records**
and **actual execution counters/timings** across five categories:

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
