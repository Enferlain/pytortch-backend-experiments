# cubecl_torch: target architecture

Status: **active reference** (drafted 2026-11-04; updated 2027-01-01 after `narrow-integer-storage`,
`fp8-storage`, `float64-storage`, CubeCL `56c1012c5`/CubeK `89e86be8f` sync,
`reduction-combiners-coverage`, `graceful-gil-free-fallback`, `dynamic-symbolic-indexing`,
`index-expr-completeness`, `multi-dim-reductions`, `rng-coverage`, `indirect-reductions`,
`effects-mutation-scatter`, `online-softmax-reductions`, `cuda-graph-capture`,
`scan-sort-bucketize`, `matmul-conv-templates` Checkpoints 1–3, and
`native-vectorcall-dispatch` Checkpoints 1–3). It settles how we
approach the project, so that later changes are measured against one statement instead of fragments
in memories, beads and reviews. Sources: the discussion of 2026-11-04 (bead `zah.11`), the external
review [`external_pilot_110426.md`](external_pilot_110426.md), and the bd memories
`settled-approach`, `work-direction-2026-12-01`, `decision-verification-is-a-diagnostic`,
`feedback-fix-the-system-not-route-around`, `upstream-changes-are-fine` and
`pre-consolidation-is-history`. The module tables in
[`cubecl_torch/README.md`](../cubecl_torch/README.md) describe the code as it is; this document
says where it is going.

## The goal

Use the CubeCL ecosystem where PyTorch's Inductor uses Triton today, without losing to Triton on
accuracy, speed, memory use or first-call cost. "The ecosystem" is CubeCL, CubeK, and Burn where
it shows how they are meant to be driven. Standalone custom ops come on top, at any time.

> `cubecl_torch` is an Inductor codegen backend. It translates Inductor-scheduled computation
> into native CubeCL-ecosystem programs while preserving PyTorch's semantic and runtime
> contracts. It does not maintain its own physical GPU scheduler: CubeK and CubeCL own physical
> mapping, blueprint inference and tuning, and missing capabilities are fixed there, in our copy
> under `sources/`. Triton is the differential oracle and the accuracy and speed floor, not the
> source of production policy.

Short form: **consume Inductor's semantic schedule and facts; let the CubeCL ecosystem choose the
physical realization.** Inductor is upstream of us; Triton's implementation of Inductor is beside
us.

## Why this needs writing down

The native plan catalog, its admission rules, and a first-use tuner that compiles, output-checks
and times every candidate were not designed for `cubecl_torch`:

- Stage 5, an experiment, chose "named physical alternatives plus empirical selection" to explore
  performance while keeping numerics as the frozen baseline had them.
- The consolidation (2026-10-20) carried it over unchanged, on purpose: it was a behaviour-preserving
  refactor proved by byte-identical output.
- Every change since added strategies and rules to it (Welford, multi-output, wide workgroups,
  cubecl-tile, the bridge), because "add a strategy and its admission rules" was the established
  way to add a capability. Nobody re-decided the structure.

The pieces of the architecture that did exist (purpose, scope, CubeCL/CubeK first, Triton as the
floor) agree with each other. The layer between Inductor's kernel and the GPU program was never
defined, and the inherited catalog filled it. Today's problems sit there: the rule soup, the
3–15× first-call cost, plans admitted outside Triton's band, and fixes that kept converging on
Triton's structure one patch at a time.

## What Inductor gives us, and what it decides for Triton

Inductor produces two kinds of output. We consume the first and not the second:

1. **The semantic schedule and facts: what to compute.** Fused kernel bodies and which operations
   share a kernel; iteration spaces, reduced axes, index expressions, masks; dtypes and upcasts;
   layouts, strides, alignment and divisibility; access-pattern hints (`INNER`, `OUTER`); memory
   planning and kernel order; mutation and other effects.
2. **Choices made on Triton's behalf: how to realize it on Triton.** Block sizes, warp counts,
   pipeline stages, persistent or looped rows, config lists and their autotuning.

Inductor draws this line itself. `SIMDKernel.should_use_persistent_reduction` is left to
subclasses ("defined in subclass") and Triton's decides it; Inductor's Halide backend receives the
same schedule and hands realization to Halide's autoschedulers.

**The grey zone.** Some decisions made with Triton in mind are already in the graph we receive:
split reductions (`num_splits` uses the SM count, skipped when a backend declares
`REDUCE_TO_SINGLE_ELEMENT`), fusion (the backend's scheduling can refuse), Welford as a tuple
reduction (`TUPLE_REDUCTION`). We consume these by default; they are part of the computation and
split reductions set accumulation order. Where the ecosystem would do better, the channel is
Inductor's: declared `BackendFeature`s and the scheduling hooks, not re-deciding inside our
backend.

## Who owns what

Triton does three jobs under Inductor; Inductor makes a fourth set of decisions itself.

| Job | Inductor + Triton | Owner here |
| --- | --- | --- |
| Operations, fusion, split and tuple reductions, memory planning | Inductor | Inductor; we declare capabilities |
| Kernel program for a fused body | Inductor writes a Triton block program | `cubecl_torch` translates the body; the program is a CubeK routine or CubeCL kernel |
| Physical mapping: threads, planes, vector loads, partials, reduction tree | the Triton compiler, through its layouts | CubeK routines (blueprints) and cubecl-tile |
| Configs, tuning, launch, caching | Inductor's heuristics, Triton's autotuner and launcher | CubeK blueprint inference, CubeCL's tuner and runtime |
| Numerics switches (`emulate_precision_casts`, division rounding, FMA contraction) | Inductor config | Inductor config, honoured by `cubecl_torch` |
| Streams, storage lifetime, aliasing, launch validation | Inductor's Triton launcher | `cubecl_torch`, PyTorch's runtime contract |

CubeCL is lower level than Triton: nothing in CubeCL itself maps a block program to threads. The
ecosystem fills that layer with CubeK routines and cubecl-tile, and Burn shows how to drive them.
Stage 5 filled it with its own structures, which is where the per-scenario rules come from. They
are the price of owning structures, not inherent to the problem.

What stays ours: the Inductor integration, PyTorch's runtime contract (the runtime bridge), the
qualification and measurement harnesses, and our changes to the ecosystem in `sources/`.

## Capability-directed lowering

For each scheduled kernel `cubecl_torch` asks a small question: *which ecosystem mechanism can
express this program?* It does not ask the large one (topology, vector width, accumulators, merge
order, launch shape); that belongs downstream. Real fused kernels have several regions (RMSNorm:
`x*x → sum → rsqrt → *x`), so routing is by what a mechanism can express, not by a kind label.

Mechanisms, most native first:

1. **CubeK tile-stack reduce with the body in its read/write hooks (`TileOperand` and
   `DestinationLaunch`).** `sources/cubek/crates/cubek-reduce` exposes generic
   `ReduceCandidate::list(hw)` and `launch_unbound_to::<I, O>`; `cubecl_torch/native/bridge/src/fusion.rs`
   replays Inductor's recorded schema-3 prologue/epilogue inside `RecordedReadOperand` and
   `RecordedWriteDestination` without materializing intermediates.
2. **Composed reductions with per-element consumers** (one or more reductions coupled with
   reduction-scope consumer passes and optional outer-scope stores). Built in `sources/cubek`
   (`cubek-microkernel::compose` + `cubek-reduce::compose`) by generalizing cooperative
   row-ownership (`Unit`, `CubeGroups`, `Plane`, `Cube`), SSA `Sequence`-backed `HeldRow` with
   `HeldLineFamily`, and `Streaming` fallback; lowered generically from Inductor's schema-3 SSA DAG
   in `cubecl_torch/native/bridge/src/composed/` (`ComposeCandidate::list`, `select_by_rule`,
   and dynamic `CUBEK_RULE`). Burn's legacy `reduce_broadcasted` (`tracel-ai/burn @ 35589bf`, local
   gitignored `.stage0-sources/burn/.../reduce_broadcasted/launch.rs`) was audited and rejected
   because it only runs pre-tile-stack `UnitRoutine` (one thread per row).
3. **CubeK matmul and convolution templates with fused epilogues (`cubek-compose` + `cubek-matmul` + `cubek-convolution` + `cubecl-tile`).** Shared `CompiledComposeLaunch<O, I>` + `TileTensorTemplate` rebinding + resource-aware SM-occupancy `TimePredictor` (`HardwareProperties` register/SMEM/block residency + wave quantization) + deferred `CubeCLMultiTemplateBuffer` lowering for `mm`/`addmm`/`bmm`/`baddbmm` and native NHWC `conv2d` (`fwd`/`dX`/`dW`), fusing arbitrary pointwise epilogues via vectorized `RecordedWriteDestination` while preserving Inductor's `store_output` rounding boundaries and clean `inductor_extern` cuBLAS/cuDNN realization.
4. **Plain CubeCL kernels** for pointwise work.
5. **None fits:** extend the ecosystem in `sources/`, as deeply as needed. A new local physical
   strategy is the last resort and is classified like any other rule.

Whether 1–4 cover Welford, multiple outputs, argmax ties and masked bodies is not known; it is
established by running them, not by reading.

## Selection, accuracy and tuning

**Why Triton needs no rule soup.** Triton has one template per kernel kind: each thread
accumulates its share in a loop, then a tree merges the partials. Configs only change parameters
of that one structure, so accuracy is a property of the template, and choosing a config needs no
output check. Inductor gives one config per known reduction class and a short list (about six)
for the default class and persistent rows, which it times. Selection and tuning work when
candidates share a structure; they become rule soup when candidates are different kernels, as our
catalog's are.

So:

- **Qualify structures, choose parameters.** A CubeK routine with its blueprint parameters is one
  structure; it is qualified offline against Triton's band, and the selector only picks
  parameters.
- **Selection is the ecosystem's, and how it selects is open.** It can be blueprint inference,
  tuning, cached tuning, a hybrid, or something better we build into CubeK/CubeCL; what is fixed
  is that it lives in the ecosystem and meets Triton's floor, including first-call cost.
- **For now, the default is CubeK's zero-tuning selection rule (`select.rs`),** a compile-time
  rule applied per geometry (and resolved dynamically per launch via `CUBEK_RULE` for dynamic
  shapes), as Triton's heuristic is, because CubeCL's autotuner does not yet meet the first-call
  floor. This is the current migration state, not a permanent rule; where the rule falls short on
  accuracy or speed, the fix goes directly into `sources/cubek` (as done in Stage 3 for pairwise
  trees, 16-plane cubes, and the hypercube crossover). The temporary `mapping="inductor"` stopgap
  has been retired.
- **No runtime verification or costly measurement by default.** The per-candidate output check and
  CUPTI multi-round timing are development diagnostics. Offline qualification
  (`testing/harnesses/qualification.py`, `testing/results/qualification-<gpu>.json`) replaces the runtime
  check; a plan outside the band on any GPU is not admitted.
- **CubeCL's tuner is our tuner, and we change it until it meets our needs.** Measured on Burn's
  default path it costs 2.3–2.6 s per sum on a first call (compiling all 5–6 candidates first) and
  its picks are noisy (single-launch event timing). Those are fixed in `sources/cubecl` (batched or
  kernel-duration timing, candidates pruned by blueprint inference or priority groups, the
  persistent tune cache), as deeply as it takes, never routed around by writing another beside it.
  `inductor/tuning.py` shrinks to glue. Once the tuner meets the floor, whether it runs on the
  default path is decided by measurement, not by today's default.

## Triton's role, and how we compare

Triton is the differential oracle, and the place to look when we lose: its PTX/SASS, mapping, load
pattern and reduction tree explain why, and the difference becomes a general ecosystem capability.
A CubeCL kernel physically unlike Triton's that is in its band, at least as fast, and no worse in
memory and first-call cost is a success.

The comparison is per kernel: the same fused kernel from Inductor, generated once by Triton and
once by us, same inputs and launch context, judged on the accuracy band, pinned kernel time under
ncu, memory traffic, first-call cost and launch cost, at matched settings and without tolerance
margins. Whole workloads (scoreboard: SDXL, Anima, optimizer) come on top to catch integration
effects.

## Classifying rules

Every project-local rule is one of three kinds, recorded where it lives:

| Kind | Where it lives | Examples today |
| --- | --- | --- |
| **PyTorch contract** | stays in `cubecl_torch` | bridged launches don't `record_stream` by default, as PyTorch ops don't (memory `bridge-record-stream-decision`); bridged launches refuse misaligned addresses a vectorized load would fault on (`inductor/bridged.py`); `_use_metadata_pool` (`runtime/launch.py`) relies on PyTorch's private `torch._C._cuda_{beginAllocateCurrentThreadToPool,endAllocateToPool,releasePool}` + `graph_pool_handle()` APIs to isolate cached metadata from `cudagraph_trees` warmup pools without triggering `~MemPool()` on poisoned CUDA contexts (re-verify on PyTorch upgrades alongside `inductor/overlay.py`) |
| **Physical policy** | moves to CubeK/CubeCL | which routine/configuration a reduction gets (`sources/cubek/crates/cubek-reduce/src/kernels/select.rs`); balanced pairwise trees, 16-plane cubes, and hypercube thresholds live in `sources/cubek` (`sources/NOTES.md`) |
| **Triton-parity experiment** | temporary, with a deletion criterion | `legality.cubek_qualification_reason`: offline-qualification gate over opaque CubeK candidates (retired per capability as CubeK families qualify); atomic fp32 hold-out in `_evaluate_cubek_entries`; the uncompensated native plans refused for float32 sums over 2048+ elements (`legality.LEGACY_FLOAT32_SUM_MIN`): a restriction on the frozen legacy path, deleted with those families; Welford's and persistent 1-arg `online_softmax_reduce`'s use of Inductor's persistent heuristic (`inductor/codegen.py`): physical policy in our semantic layer, to classify |

The full sweep of `inductor/legality.py`, `inductor/reduction_policy.py`, `inductor/tuning.py` and
`native/src/plan.rs` has not been done yet.

## How changes are made

- **Name the mechanism.** A new strategy, rule or tool says which mechanism it implements and where
  that mechanism lives in Triton, Inductor, CubeK, CubeCL or Burn. If it can't, it doesn't go in
  without the user's agreement.
- **Say whether it moves toward or away from this target,** in the OpenSpec design step.
- **Second fix of the same kind: stop** and look for the mechanism. Check beads (with notes),
  memories, results and history for earlier encounters first.
- **Run upstream end to end before designing around it.** When an ecosystem mechanism falls
  short, determine why before creating any parallel project-local mechanism. Then extend, replace,
  extract (from Burn, for example) or restructure the ecosystem machinery in `sources/` as deeply
  as necessary; the existing implementation is not something to preserve for its own sake. What
  is ruled out is a redundant system beside it, built without understanding why the existing one
  isn't suitable ("it's slow, so we write our own"). No change is shaped for upstream acceptance;
  real upstream issues go in `sources/NOTES.md`.
- **Baseline first.** Reach Triton's baseline Triton's way before improving on it, and don't go
  deep on one topic before the whole picture exists.
- **One measurement toolkit.** Pinning, the band, ncu timing and first-call timing written once.
  Pinning has five copies today (`cubek_band.pin`, `tile_band.pin`, `timing` pinned select, test
  helpers, `testing/harnesses/qualification.py`); the next change that touches one folds them together.

## Where we are

| Piece | Today | Target |
| --- | --- | --- |
| Front end | `CubeCLScheduling(SIMDScheduling)`, registered with `register_backend_for_device`; admission and fusion in `inductor/admission.py`; explicit `fallback="strict"\|"graceful"` and decoupled `cpu_policy="strict"\|"auto"\|"aten"\|"cpp"` (`inductor/fallback.py`, `inductor/node_fallback.py`) reusing Inductor's ATen `FallbackKernel`, CPU dispatch, `DeviceCopy`, and AOTAutograd `inner_compile` with 5-way `FallbackRecorder` provenance (`inductor_extern`, `cpu_execution`, `node_fallback`, `inner_graph_fallback`, `region_fallback`) and zero execution-time retry; full CUDA graph capture & `torch.compile(..., mode="reduce-overhead")` (`4z8.10`) reusing Inductor's `cudagraph_trees`, parameter-only `cuda_ptx_write_words` metadata writes, per-device `_metadata_pool` isolation, `compile_backend.reset()`/`configure_backend()`, capture-safe cold selection bypass, and conservative manual-capture refusal for cold compilation and eager fallbacks; deferred downstream-fusion-aware matmul (`mm`/`addmm`/`bmm`/`baddbmm`) and native NHWC `conv2d` (`fwd`/`dX`/`dW`) templates (`inductor/templates.py`, `inductor/matmul_runtime.py`, `inductor/conv_runtime.py`) plus GIL-free, Triton-free `mode="max-autotune"\|"max-autotune-no-cudagraphs"` (`4x9.14`) | unchanged in kind; fusion declared from ecosystem capabilities; future `cubecl-cpu` plugs into `cpu_policy` |
| Kernel body | recorded by `CubeCLKernel`, compiled by our Rust descriptor compiler (`native/src`) in a separate process | the same body replayed in CubeK hooks or a CubeCL kernel, in-process through the bridge |
| Physical plans | native catalog: 42 plans (`compiler/plan.catalog`), 11 Welford (legacy `tile_row_sum` retired); legality in `inductor/legality.py` and `native/src/plan.rs` | **frozen**: no new strategies; reference and fallback; families retire one at a time |
| Ecosystem path | runtime bridge (`native/bridge`, `runtime/bridge/`, `inductor/bridged.py`) over CubeK's unified `cubek-compose` (`CompiledComposeLaunch<O, I>`, resource-aware SM-occupancy `TimePredictor`, `TileTensorTemplate`), `cubek-reduce` (`TileOperand` + `DestinationLaunch` + coupled `ComposeProgram`, multi-axis `ComposeRoutineProblem::stated_composed_axes`, generic `ReduceCandidate`/`ComposeCandidate` + `select.rs` zero-tuning rules), `cubek-matmul`, `cubek-convolution` (with `PreparedLaunch`, `ConvOutput::Sink`, and vectorized per-channel bias), `cubek-scan`, `cubek-sort`, and `cubecl-tile` (`Carrier` UB-free wrapping, `Monoid::BitXor`, `Monoid::FMax`, `Welford`, `OnlineSoftmaxPair`, validity-aware `Indexed`): covers plain float `sum` (`CUBEK_REDUCE`), fused single-reduction unmasked prologue/epilogue reductions (`FUSED_REDUCE` across `sum`/`prod`/`max`/`min`/`fmax`/`any`/`xor_sum`/`argmax`/`argmin` including strided columns), generic composed reductions (`COMPOSED_REDUCE`, 1–4 reductions, `K >= 1, M_k >= 1`, uniform value-accumulator dtype across `float32`/`float64`/`int8`/`int16`/`int32`/`int64`/`uint8`/`bool`, covering `sum`, `prod`, `max`, `min`, `fmax`, `any`, `xor_sum`, `welford_reduce`/`welford_combine`, 1-/2-operand `online_softmax_reduce`, and all 6 `arg*` variants with `reduction_component` projections, single-pass `max(dim)`/`min(dim)`, and multi-segment physical reduction layouts with host-proven `OpVecPlan` inner-segment vectorization), cooperative `scan`/`sort` (`cubek-scan`/`cubek-sort`), and fused-epilogue `mm`/`addmm`/`bmm`/`baddbmm` & native NHWC `conv2d` (`fwd`/`dX`/`dW`) templates via vectorized `RecordedWriteDestination`. Masked/indirect reductions (`4z8.25`, including masked split Stage-0 producers), mixed-accumulator multi-reductions, strided-column multi-reductions (`layernorm_bwd K1`), non-contiguous strided-innermost multi-segment reductions, and atomic fp32/fp64 remain on the native path | CubeK provides and selects in-band structures itself across all reduction families, matmul, convolution, and attention |
| Selection | plain, fused, and composed reductions across floats, integers, `bool`, Welford, `online_softmax_reduce`, and `arg*` use CubeK's zero-tuning `select.rs` rules (`tuning_bypass`, with dynamic `CUBEK_RULE` resolution); pure RNG pointwise kernels (`rand`, `randn`, `randint64`, plus same-domain unmasked pointwise fusions) and `"read_write"`/`"partial_write"` pointwise kernels (in-place mutations, AdamW, `INPLACE_BUFFERS`, composing cleanly with RNG for `F.dropout(..., inplace=True)`) use deterministic zero-tuning max-legal 16B `vector_pointwise` selection with zero scratch cloning; schema-3 indirect reductions (`4z8.25`, including masked split Stage-0) and `"read_write"`/`"partial_write"` reductions (`4z8.9`) use deterministic zero-tuning native scalar reduction selection; matmul and native NHWC `conv2d` templates (`4x9.14`) use deferred `CubeCLMultiTemplateBuffer` resolution — post-`eza` (`44m`), default mode keeps unfused standalone contractions, non-advantageous convs, and medium/large GEMM epilogues on `inductor_extern` cuBLAS/cuDNN + fast-dispatched CubeCL epilogue (fusing in default mode only proven small batched BMM `b > 1, m/n/k <= 128` and tiny-M eager decode `m <= 16` in fp16/bf16), while `mode="max-autotune"` / `"max-autotune-no-cudagraphs"` benchmarks top-K shortlisted CubeK candidates against `ExternKernelOut + compiled CubeCL epilogue` via interleaved CUDA-graph rounds; warm launches across native PTX, bridged/fused/composed reductions, scan, sort, matmul, and conv dispatch through a thin free-threaded PEP 590 vectorcall C++20 extension (`native/fast_dispatch/`, `runtime/fast_dispatch.py`, `eza`) consuming immutable Python-precomputed execution contracts (~7–14 µs warm wrapper on RTX 3080, matching or beating Triton E2E with `PYTHON_GIL=0`; 4-thread free-threaded bridged launches scale cleanly via `CallingThread` `ReentrantRwLock` + per-stream `EventStream` locking + per-stream bridge handle caches (`zah.3`), dropping 4-thread `row_sum`/`ln_welford` from ~301–303 µs to ~17–21 µs per-thread and 4.8 µs median aggregate [~208k–209k/s] with 0 `futex` contention; mid-run compilation during live execution (`9zp`) is protected by `_COMPILE_LOCK` serializing Inductor forward and lazy AOT backward compilation while keeping warm execution lock-free, `ScopedAllowThreads` detaching CPython 3.14t thread state around native/bridge FFI launches to prevent 3-way STW deadlocks with `CallerAllocator`/`CallerObserver` callbacks, `_PROFILER_LOCK` + OS-TID (`device_resource_id`) / `correlation_id` CUPTI event scoping in `timing.py`/`bridged.py`, and `_AUTOTUNE_BENCH_LOCK` + `capture_error_mode="thread_local"` in `matmul_runtime.py`; unseen dynamic-shape misses tracked on `lm1`); legacy non-covered reductions keep first-use tuning with a duration-adaptive CUPTI budget (`KernelBenchmarker`, targeting ~8 ms/pass, `[4, 384]` launches, `zah.11`), while pure pointwise kernels use deterministic zero-tuning max-legal 16B `vector_pointwise(wg=256, epu=1)`, zero-tuning bridged/pointwise paths build validation-only contracts (`LoadedKernel.contract_only`) without compiling unused native baselines, and `availability.check_available` caches `source.check()` per process under the process-lifetime assumption that native builds and ecosystem sources remain fixed within a process — rebuilding or changing sources requires a fresh process, and `clear_cache()` does not reload mapped native libraries (cutting post-init cold compile to `0.21×–0.63×` Triton across pointwise, RMSNorm, LayerNorm, row_sum, fused wgrad, and AdamW on both RTX 3080 and 3090); warp-coalesced column reductions (`4z8.41`, including `masked` loads and Inductor split-K `(linear % C)` / `(linear // C)` with `C % 32 == 0`) use deterministic zero-tuning `coalesced_columns` (`[32, 4/8/16, 1]` for 16-bit/short/exact) and TwoSum `coalesced_columns_compensated` (`[32, 8/16, 1]` for float32/float64 sums > 128) with single-pass independent-reduction layer fusion and hazard-checked reduction-independent `reduction`-scope store fusion in `native/src/reduction/emit/`, bringing all 8 matched scoreboard workloads to `0.96×–1.04×` Triton on RTX 3080 and `0.89×–1.00×` on RTX 3090 with 0 fallbacks and GIL off | selection in the ecosystem at Triton's first-call and host floors across all families |
| Qualification | reproducible qualification harnesses (`testing/harnesses/stage3_qualify.py`, `testing/harnesses/composed_qualify.py`) and coverage-family records (`cubecl_torch/testing/results/coverage-families/`: `narrow-integer-storage`, `fp8-storage`, `float64-storage`, `dtype-reduction-perf-zoj-4wn`, `reduction-combiners-coverage`; plus `testing/results/graceful-gil-free-fallback.md`, `testing/results/dynamic-symbolic-indexing.md`, `testing/results/multi-dim-reductions.md`, `testing/results/rng-coverage/`, `testing/results/indirect-reductions/`, `testing/results/effects-mutation-scatter/`, `testing/results/online-softmax-reductions/`, `testing/results/cuda-graph-capture/`, and `testing/results/matmul-conv-templates/`) on RTX 3080 and RTX 3090, plus the 336-case corpus manifest (`0` diffs) and full pytest suite (`0` failed; GIL-free 3.14t execution across strict, `--on-reject fallback`, and `mode="reduce-overhead"` scoreboard runs). The entire `index` family (`4z8.18`, `4z8.22`, `4z8.26`, `4z8.8`, `4z8.7`), `rng` family (`4x9.5`: `0.689×–1.037×` Triton on 3080, `0.754×–1.013×` on 3090), indirect reductions (`4z8.25`; follow-up vectorization/fusion tracked on `1gx`), `effects` core (`4z8.9`, `4x9.12`, `4z8.31`: unified `"read_write"`/`"partial_write"` contract, user-visible/functionalized mutations, global-space PTX `atomic_add` across `f32`/`f64`/`f16`/`i32`/`i64` + `sm_90+` `bf16`, `MASKED_SCATTER_WITH_INDEX`, and pointwise `INPLACE_BUFFERS` reuse — AdamW `1.002×`/`0.997×`, `scatter_add` `f16` `0.996×`/`0.886×`, `i32` `0.968×`/`0.987×`, `mlp_chain` `1.024×`/`0.929×` at matched 8 MiB peak; CubeK `COMPOSED_REDUCE` `read_write` reuse tracked on `7gp`), `reduce-softmax` (`4x9.10`: `prepare_softmax_online` overlay, `fmaximum`, `fmax`, 1-/2-operand `online_softmax_reduce`, persistent two-pass fallback — `0.81×–0.97×` streaming `f32`/`bf16` fwd+bwd, `0.62×–0.79×` `f64`, and 3-kernel splits matching Triton across RTX 3080/3090), `cuda-graph-capture` (`4z8.10`: native `cuda_ptx_write_words` + bridged capture, `mode="reduce-overhead"` / `cudagraph_trees`, scoreboard `optimizer` `14/14` `cudaGraphLaunch` with `config_deviations == []`, `+0.00 MiB` peak allocated memory delta vs Triton across all 5 workloads on RTX 3080/3090, and `3.77×`/`2.35×` host-enqueue reduction on multi-kernel chains), and `matmul-conv-templates` (`4x9.14`: SM-occupancy `TimePredictor`, shared `CompiledComposeLaunch`, deferred `CubeCLMultiTemplateBuffer`, vectorized `RecordedWriteDestination`, matmul + native NHWC conv2d templates — `sdxl_stem_c4_bf16` `2.01×`/`2.01×` default and `2.23×`/`1.74×` max-autotune vs cuDNN+CubeCL epilogue on 3080/3090; `sdxl_l0_res` vectorized bias `out_width=8` `1.15×`/`1.30×` vs prior ~2.5×; clean `(E)` cuDNN/cuBLAS parity on large ResNet/bwd/NCHW/IEEE shapes) are implemented. The scoreboard still tracks remaining operator/effect walls (`4x9.4`, `fm5`, `4x9.15`). Candidate-level non-selected gaps are tracked on `zah.9`/`zah.11.1`/`zah.14`, hybrid retention on `zah.13`, explicit IR loop-unrolling on `zah.15`, odd-extent masked vectorization on `zah.16`, medium-row multi-row blocks on `4z8.40`, and Welford `planes=8/16` threshold on `tdt` | both GPUs, on the current build, gating admission |
| Ecosystem source | `sources/cubecl` at `56c1012c5` (`0.12.0-pre.4`, pushed to `Enferlain/cubecl` `57d06a859`), `sources/cubek` at `89e86be8f` (`0.4.0-pre.4`, pushed to `Enferlain/cubek` `51a0c1902`) plus our commits (`sources/NOTES.md`) | grows with every capability we need |

## Migration

In order; the corpus manifest, the suite and the Triton band gate each step.

1. **Qualify and refuse.** Qualification tables for both GPUs on the current build; plans outside
   the band on either are refused (temporary; deleted when the family retires).
2. **No new investment in the native path's first call.** Removing the native tuner's timing
   without losing speed would need a class-to-plan selector (the catalog again) or would accept a
   slowdown: on the 3080 qualification only 50 of 187 reduction kernels admit an ecosystem plan,
   and the tuner picks widely different native plans for the other 137. So the inherited tuner
   stays as it is while that path exists; making its timing cheaper is skipped unless it blocks
   development. Step 1's refusals keep known out-of-band structures from being offered. The
   runtime output check stays: it is a corruption guard, not the accuracy gate (that is the
   offline band); it costs nothing measurable at first use (selection's 16.2 s over ten sums is
   10.7 s timing and 5.5 s compiling); and qualification covers fixed synthetic shapes, so a
   "qualified, skip the check" record would rarely match a real kernel. Unqualified cases are
   never treated as qualified. Triton's first-call cost is a target for the ecosystem path, met as
   coverage moves there (steps 3–4, 6–8).
3. **Fused-reduction bridge (done — archived as `2026-12-01-fused-reduction-bridge`, spec in
   `openspec/specs/fused-reductions/spec.md`).** `CubeCLKernel`'s recorded body → `sources/cubek`
   tile-stack `TileOperand` / `DestinationLaunch` hooks (`native/bridge/src/fusion.rs`) with
   zero-tuning `select.rs` admission across plain and fused single-`sum` reductions (including
   split RMSNorm `wgrad` and varied non-RMSNorm fused prologues/epilogues).
4. **Reductions with a per-element pass (done — `composed-reduction-bridge` + `multi-reduction-compose` + `welford-compose-carrier`).**
   Generalized from prologue → reduction → per-output epilogue to generic reduction composition:
   - *Milestone 1 (`composed-reduction-bridge`):* single `float32`-accumulated `sum` reduction +
     per-element consumers and optional outer-scope stores (`results/composed-reduction-bridge.md`).
   - *Milestone 2A (`multi-reduction-compose`):* coupled-ready barrier-indexed `ComposeProgram`
     contract across `K >= 1` barrier layers and `M_k >= 1` parallel scalar reductions (frontend
     `admission.py`, shared schema-3 validator `native/src/reduction/{combiner,analysis}.rs`, and
     `legality.py` admit 1–4 `sum`/`max`/`min` reductions per kernel, with `mean` lowered to
     `sum / N`, while `sources/cubek` and `composed/` wire `Prod`/`Mean` at the ecosystem
     contract level), dead-slot reuse, persistent outer broadcasts, `div_rn`, generic
     floating-point `log`, and reduction-scope or outer-only outputs, admitted by default after
     dual-GPU qualification (`results/multi-reduction-compose.md`).
   - *Milestone 2B (`welford-compose-carrier`, bead `8im`):* first-class coupled `Welford<E, N>`
     carrier in `cubecl-tile` integrated into `ComposeProgram` across all four ownership topologies
     (`Unit`, `CubeGroups` `Shuffles` + `Halving`, `Plane`, `Cube`) in `HeldRow` and `Streaming`,
     lowering `welford_reduce`, `welford_combine`, mixed `welford_reduce + sum`, and
     `reduction_component` projections with pairwise `n_lines == 2` combine and scalar-weight
     streaming, admitted by default after dual-GPU qualification (`results/welford-compose-carrier.md`).
   - *Dtype & combiner expansion (done — `narrow-integer-storage`, `fp8-storage`, `float64-storage`, `reduction-combiners-coverage`, `online-softmax-reductions`):*
     extended `cubecl-tile` and `cubek-reduce` (`FUSED_REDUCE` + `COMPOSED_REDUCE`) with `float64`
     reductions (with `f64`-specific reduced-pipe warp sizing), UB-free modular integer arithmetic,
     `Monoid::BitXor` / `ReduceOperation::BitXor`, `Monoid::FMax` / `ReduceOperation::FMax` (`NaN`
     identity), coupled `OnlineSoftmaxPair` / `ReduceItemKind::{OnlineSoftmaxReduce,OnlineSoftmaxCombine}`
     with vector-max accumulation and `prepare_softmax_online` overlay (`results/online-softmax-reductions/`),
     `edge_monoid` physical padding (`All`/`Any`), independent FP `prod` qualification, and
     validity-aware coupled `Indexed` (`argmax`/`argmin` family, including single-pass
     `max(dim)`/`min(dim)` lowering and sub-16B strided column 16-plane sizing;
     `results/coverage-families/reduction-combiners-coverage.md`).
   - *Native-plan retirement status (verified):* plain `sum`, fused single-reduction unmasked
     kernels (`sum`/`prod`/`max`/`min`/`fmax`/`any`/`xor_sum`/`argmax`/`argmin`), and
     uniform-accumulator unmasked contiguous-row composed reductions (scalar, Welford,
     `online_softmax_reduce`, and indexed) now run on CubeK's zero-tuning ecosystem path; legacy
     native reduction plans remain required only for masked/indirect reductions (`4z8.25`, including
     masked split Stage-0 producers), mixed-accumulator multi-reductions, and strided-column
     multi-reductions (`layernorm_bwd K1`).
5. **Classify every rule** (table above), moving remaining physical policy into `sources/`.
6. **Expand by semantic capability:** `index` (`4z8.18`, `4z8.22`, `4z8.26`, `4z8.8`, `4z8.7`),
   `rng` (`4x9.5`), indirect reductions (`4z8.25`), core `effects` (`4x9.12`, `4z8.9`, `4z8.31`),
   `reduce-softmax` (`4x9.10`), CUDA graph capture (`4x9.2`/`4z8.29`), `scan`/`sort`/`bucketize`
   (`4x9.13`, via `cubek-scan`, `cubek-sort`, and pointwise `bucketize` closing the `masked_scatter`
   VRAM/latency gap), and matmul/NHWC conv2d templates with fused epilogues (`4x9.14`, via
   `cubek-compose`, `cubek-matmul`, `cubek-convolution`, and `CubeCLMultiTemplateBuffer`) are
   implemented; remaining capabilities include scheduling (`4x9.15`), special math (`4x9.4`),
   native `ops.dot`, deterministic scatter (`fm5`), and strided-column multi-reductions;
   CubeCL/CubeK tile-stack and Burn mined for each.
7. **Retire native families** once the ecosystem path covers their cases and meets the gates; the
   native path stays as the differential reference until then.
8. **Close remaining first-call (`zah.11`), Python boundary (`eza`), per-stream locking (`zah.3`),
   and candidate-level (`zah.9`/`zah.11.1`) gaps** against Triton.

## Open questions

- Which `BackendFeature`s and fusion limits do we declare to Inductor once routing is by
  capability, and do they change what Inductor schedules?
- When should `cubecl-cpu` (`sources/cubecl/crates/cubecl-cpu`) plug into the decoupled `cpu_policy`
  dispatch layer alongside `"aten"` and `"cpp"`?
- Is first-call cost the largest gap on real workloads? Steady-state step time on SDXL and Anima
  (scoreboard) and the cache-warm first call have not been re-measured against this plan.
