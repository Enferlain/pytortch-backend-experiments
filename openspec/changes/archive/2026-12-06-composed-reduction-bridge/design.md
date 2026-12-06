# Design

## Context

See `proposal.md` for motivation and `specs/composed-reductions/spec.md` for behavioral contracts.

Following `fused-reduction-bridge`, pure reduction kernels (`PerElement -> Reduction -> PerOuter`) are lowered generically through `sources/cubek/crates/cubek-reduce` (`ReduceCandidate::list(hw)`, `select_by_rule`, `launch_unbound_to`), bridged by `cubecl_torch/native/bridge/src/{fused.rs, fusion.rs}` (`RecordedBuffer`, `CoordMapping`, `RecordedReadOperand`, `RecordedWriteDestination`, `cubecl_stage0::replay`). Any schema-3 reduction kernel that also has per-element consumers after the reduction (an `"iteration_scope": "reduction"` store, or any post-reduction op reading a reduction-varying value) is currently refused by `fused_operand` in `cubecl_torch/inductor/legality.py` and falls back to legacy native reduction plans.

Inspecting upstream `sources/cubek` and `.stage0-sources/burn` establishes our starting point:

- **Burn's `reduce_broadcasted`** (`tracel-ai/burn @ 35589bf`, local gitignored `.stage0-sources/burn/crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/launch.rs`) only dispatches the obsolete pre-tile-stack `UnitRoutine` (one thread per row, no plane or cube cooperation) and is **not** adopted.
- **CubeK's tile-stack `cubek-microkernel` and `cubek-rms-norm`** (`sources/cubek/crates/cubek-microkernel/src/rms_norm/`, `row_store/`, and `sources/cubek/crates/cubek-rms-norm/`) already implement the right physical primitives:
  - `HeldRow<E, N>` and `HeldRowShape` (`MAX_LINES_PER_UNIT = 16`): per-unit register retention of strided lines between Pass 1 and Pass 2.
  - Three cooperative row-ownership topologies: `Plane` (1 warp/row), `Cube` (2/4/8/16 warps/row), and `CubeGroups` (multi-row cubes with power-of-2 groups `1..=plane_dim`).
  - `RowStore` / `CubeStore` / `OwnerLines` and `DestinationLaunch`.
- **Why `cubek-rms-norm` cannot be wrapped directly**:
  1. `HeldRow::load`/`write` hardcodes `wide * wide`, `rsqrt(sum / D + eps)`, and `normalized * weight` over a single float element type; it cannot represent arbitrary DAGs, multiple full-domain inputs, shared intermediate expressions, mixed-precision casts, broadcasts, or secondary outer-scope stores (`rstd[x]`).
  2. `CubeRmsNormMicrokernel` is register-held only and declines geometries that exceed `MAX_LINES_PER_UNIT` or per-unit register limits; a generic composed-reduction family must also support streaming (re-read) realizations so long rows and multi-input bodies remain served.
  3. `HeldRow::load` (`partial += ...`) and `cube_rms_norm_microkernel` / `cube_groups` (`for p in 0..planes { sum += slots[p]; }`) accumulate sequentially, whereas `cubek-reduce` already implements balanced pairwise `Monoid::reduce`, `Accumulable::across_row`, and warp-shuffle plane trees (`across_planes_scalar` / `across_planes_shuffle`).

Captured real Inductor schema-3 descriptors confirm the exact IR structure we must lower generically:
- **`rmsnorm_fwd`**: `load(x)` -> `x*x` -> `sum` -> `rstd = rsqrt(sum/D + eps)` -> `store(outer, rstd)` + `load(w)` -> `store(reduction, x * rstd * w)`.
- **`rmsnorm_dx`**: `load(dy)`, `load(w)`, `tmp2 = dy * w`, `load(x)`, `tmp4 = tmp2 * x` -> `sum` -> `load(outer, rstd)`, `c = sum * rstd^2 / D` -> `store(reduction, rstd * (tmp2 - x * c))`. Note that **both** an original input (`x`) and a computed intermediate expression (`tmp2 = dy * w`) cross the reduction barrier, while `rstd` is an outer-domain load read in both per-outer and per-element ops.
- **`row_center` / `l2_norm`**: single full-domain load `x`, trivial or squared producer, scalar outer transform, per-element consumer reading `x`.
- **Future multi-reduction shapes** (`softmax`, `layernorm`): sequential chains of `PerElement -> Reduction -> PerOuter -> PerElement -> Reduction -> ... -> PerElement`, where intermediates like `d = x - mean` (LayerNorm) or `exp(x - m)` (Softmax) cross reduction barriers.

## Goals / Non-Goals

**Goals:**
- Derive computation regions, iteration domains, and cross-stage value dependencies purely from Inductor's recorded schema-3 SSA DAG with zero workload-specific templates.
- Establish an ecosystem-owned composed-reduction routine family in `sources/cubek` that reuses `cubek-reduce` carriers/monoids/balanced trees and generalizes `cubek-microkernel` `HeldRow`, cooperative ownership, and streaming execution behind opaque candidates and zero-tuning selection.
- Reuse `cubecl_torch/native/bridge/src/fusion.rs` (`RecordedBuffer`, `CoordMapping`, `replay::emit`) so multi-stage replay shares one memory/aliasing/indexing implementation.
- Preserve exact extension seams for non-`sum` monoids and independent, coupled, and dependent multiple reductions without replacing the fundamental abstraction.

**Non-Goals:**
- Implementing multi-reduction kernels (Softmax, LayerNorm, Welford) or non-`sum` reduction operations (`max`, `min`, `prod`, `argmax`) in Milestone 1 (their interfaces are designed here; admission remains deferred).
- Masked regions, indirect indices, RNG (`rand`/`load_seed`), or buffer mutation.
- Modifying `cubek-rms-norm`'s existing public API or Burn's legacy `reduce_broadcasted`.
- Solving standalone warm host overhead or cold first-call compilation latency already tracked in beads `17v` and `zah.11` (we measure both as qualification gates and avoid regressing them).

## Decisions

### Decision 1: Domain-Typed Stage-DAG Derived from Schema-3 SSA Ops

**Choice:** Represent a schema-3 kernel generically as a **stage DAG** derived deterministically by dataflow analysis over `semantic["ops"]`, with no pattern matching on formulas or buffer roles:

1. **Domain inference (`Outer` vs `Element`)**:
   - Every SSA op is assigned an iteration domain:
     - `constant` and `index` expressions without `{"op": "reduction"}` -> `Outer`.
     - `load` whose index does not reference `reduction` (equivalently, `reduction.strides` all `0`, e.g. `rstd[x]`) -> `Outer`.
     - `load` whose index references `reduction` (full-domain e.g. `x[x, r]` or outer-broadcast e.g. `w[r]`) -> `Element`.
     - `reduction` / `reduction_component` -> collapses `Element` input(s) to `Outer`.
     - Elementwise / cast ops -> `Element` if any input SSA op has domain `Element`, else `Outer`.
     - `store` -> explicitly tagged by `iteration_scope` (`"outer"` -> `Outer`, `"reduction"` -> `Element`).
2. **Barrier layering (topological reduction depth `d`)**:
   - Each op gets a reduction depth `d(op)`:
     - `d(op) = 0` if `op` has no transitive reduction dependency.
     - For a `reduction` op `r`, `d(r) = 1 + max_{a in args(r)} d(a)`.
     - For any other op, `d(op) = max_{a in args(op)} d(a)` (with `0` if nullary).
   - Grouping ops by `(depth, domain)` yields an alternating sequence of regions:
     - `PerElement(k)`: `Element`-domain ops at depth `k` (and `"reduction"` stores at depth `k`), feeding `Barrier(k)` when `k < K`.
     - `Barrier(k)`: all `reduction` ops at depth `k + 1` (multiple independent reductions share one barrier; coupled reductions like Welford share a single tuple carrier inside one barrier).
     - `PerOuter(k)`: `Outer`-domain ops at depth `k + 1` (and `"outer"` stores at depth `k + 1`).
3. **Cross-stage live cuts**:
   - **`ElementLive(i -> j)`**: `Element`-domain SSA values produced in `PerElement(i)` and consumed in `PerElement(j)` (`j > i`), paired with their minimal defining sub-DAG in `PerElement(i)` so physical realizations can independently choose **retain**, **reload**, or **recompute**.
   - **`OuterLive(k -> >k)`**: `Outer`-domain SSA values computed in `PerOuter(k)` (or depth-0 `Outer` loads like `rstd[x]`) consumed by downstream `PerElement` stages; these are the exact scalars broadcast across a row's owning units after `Barrier(k)`.

For **Milestone 1** (one `sum` reduction + per-element consumers), this general DAG specializes cleanly to `K = 1`:
`PerElement(0) -> Barrier(0: 1x sum f32) -> PerOuter(0, optional outer stores) -> PerElement(1, >=1 reduction stores)`.

**Alternatives considered:**
- *RMSNorm-shaped template (`scale(reduce(f(x))) * g(x)`)*: Rejected. Cannot express `rmsnorm_dx` (shared intermediate `dy * w` + 2 cross-stage values + outer `rstd` load), multi-output composed reductions, or future Softmax/LayerNorm chains without adding per-pattern special cases.
- *Graph-level split into two separate kernels (pure reduce + pointwise)*: Rejected as the semantic model because it forces global-memory materialization of intermediates and double global traffic for rows that fit in registers or L1; however, note that a multi-launch workspace strategy remains a valid *physical* realization behind CubeK's candidate interface for extreme extents.

### Decision 2: Ecosystem Placement and Concrete Reuse Audit in `sources/cubek`

**Choice:** Place the generic row-composition microkernel building blocks in `cubek-microkernel` (a new `compose` module sharing primitives with `reduce` and `rms_norm`) and the composed-reduction routine family, candidate enumeration, preparation, estimation, and zero-tuning selection in `cubek-reduce` (under a `compose` module, gated by the existing `reduce` / `row-store` features).

**Reuse audit (what is reused directly vs generalized vs newly built):**
- **Reused directly from `cubek-reduce` & `cubek-microkernel::reduce`**:
  - `ReduceOperation`, `Monoid`, `Accumulable` / `ReduceCarrier` (`ValuesReduceCarrierFamily`, and future `IndexedReduceCarrierFamily` / tuple carriers).
  - Balanced pairwise within-line and warp-shuffle reduction (`Accumulable::across_row`) and balanced plane merge (`across_planes_scalar`, `across_planes_shuffle`, `across_planes`) — eliminating `cubek-rms-norm`'s sequential `partial += ...` and `for p in 0..planes { sum += slots[p]; }` loops so composed reductions inherit `cubek-reduce`'s float32 numerical accuracy.
  - `Geometry` axis normalization, `Hardware` queries, `KernelEstimate`, `Decline`, and the opaque `Candidate` / `try_prepare_problem` / `select_by_rule` contract.
- **Generalized from `cubek-microkernel::rms_norm` & `row_store`**:
  - `HeldRow` / `HeldRowShape`: generalized from a single `Vector<E, N>` slot to a `#[cube]`-generic `HeldSlot` tuple/array holding `M` typed per-line values chosen by the physical retention plan.
  - Cooperative row ownership: `Unit`, `CubeGroups` (sub-warp / warp / multi-warp power-of-2 groups per row), `Plane` (1 warp per row), and `Cube` (multi-warp per row), using balanced `Monoid` group-combine instead of `GroupSum`'s sequential plane sum.
  - `RowStore` / `CubeStore` / `OwnerLines` / `DestinationLaunch`: reused where a single plain/packed output fits directly, while multi-output / arbitrary-index `"reduction"` stores write through the generic `fusion.rs` replay sink.
- **Newly built in `sources/cubek`**:
  - `ComposeRoutineProblem`, `ComposeCandidate` (enumerating both `HeldRow` and `Streaming` routine families), `ComposePrepared` (with `prepared_group` deduplication key), `ComposeSelect` (zero-tuning rule over geometry + live-value byte budget), and the `#[cube]` stage-hook traits (`ComposeStage0`, `ComposeOuterStage`, `ComposeStage1`).

**Alternatives considered:**
- *Separate new crate `cubek-compose`*: Viable, but duplicates `ReduceOperation`/`ReduceElements`/`ReduceKey` normalization and requires wiring a new Cargo crate through `sources/cubek` workspace and `cubecl_torch/native/bridge/Cargo.toml`. Putting `compose` inside `cubek-reduce` (backed by `cubek-microkernel::compose`) maximizes direct sharing of `Monoid`/`Accumulable`/balanced trees and keeps `cubek-rms-norm` untouched.
- *Extending `cubek-rms-norm`*: Rejected because `cubek-rms-norm` is specifically shaped around single-input RMSNorm with `epsilon` and `weight` arguments and lacks `ReduceOperation`/`Monoid` carriers and streaming fallbacks.

### Decision 3: `HeldRow` as Physical Retention Mechanism with Streaming Fallback

**Choice:** Decouple the semantic stage DAG from physical value-retention and pass structure:

1. **Physical retention analysis (Retain vs Reload vs Recompute)**:
   - Given `ElementLive(0 -> 1)` and its defining sub-DAG, we derive a minimal **retention candidate set**:
     - If a live value is a pure widening cast of an input load (e.g., `tmp1 = cast(f32, tmp0: bf16)` in bf16 `rmsnorm_fwd`), the retention candidate is the narrower source `tmp0: bf16` (halving register footprint while replaying the cheap cast in Stage 1 bit-identically).
     - If a live value is an intermediate expression combining multiple loads (e.g., `tmp2 = mul(dy, w)` in `rmsnorm_dx`), retaining `tmp2` (1 slot) is cheaper than retaining `{dy, w}` (2 slots) and avoids recomputation.
     - Outer-broadcast loads (`outer.strides == 0`, e.g. `w[r]`) are tiny across the grid and L1/L2-hot; retention policy can exclude them when not already folded into a live intermediate, reloading them in Stage 1 to save registers.
   - The resulting `live_bytes_per_elem` (and per-slot dtypes) is passed into `ComposeRoutineProblem`.
2. **Coexisting physical realization families in `ComposeCandidate::list(hw)`**:
   - **Register-held (`HeldRow`) routines** (`UnitHeld`, `CubeGroupsHeld`, `PlaneHeld`, `CubeHeld`):
     - Pass 1 evaluates `Stage0` on each unit's assigned lines, feeds reduction inputs into the balanced `Accumulable` carrier, and stores the retained slots in per-unit `HeldRow` registers.
     - Cooperative reduction merges across lanes/planes; the row leader executes `OuterStage` (including any `"outer"` stores) and broadcasts `OuterLive` scalars via warp shuffle (within a plane/group) or shared memory (across planes in a cube).
     - Pass 2 iterates over the unit's `HeldRow` registers and executes `Stage1` (consuming held slots directly, reloading any unretained broadcast loads, and writing `"reduction"` stores) with **zero global re-reads** of retained full-domain inputs.
     - `prepare()` enforces exact register-footprint limits (`lines_per_unit * live_bytes_per_elem` against the hardware's per-unit register budget and `MAX_LINES_PER_UNIT`), declining cleanly before register spilling can occur.
   - **Streaming (re-read) routines** (`UnitStreaming`, `CubeGroupsStreaming`, `PlaneStreaming`, `CubeStreaming`):
     - Pass 1 runs `Stage0` into the balanced `Accumulable` carrier with zero `HeldRow` register storage.
     - Barrier + `OuterStage` + `OuterLive` broadcast use the exact same cooperative mechanism.
     - Pass 2 re-walks the row's lines and runs `Stage1` with the required Stage-0 sub-DAG re-evaluated from global memory (typically hitting L2/L1 cache) and writes `"reduction"` stores.
     - Serves all row extents and high-live-value bodies where `HeldRow` declines, guaranteeing full coverage without register spills or local-memory traffic.
   - **Zero-tuning selection (`ComposeCandidate::select_by_rule`)**:
     - Mirrors `cubek-reduce/src/kernels/select.rs`: chooses ownership topology (`CubeGroups` / `Unit` vs `Plane` vs `Cube`) from `(outer_rows, reduction_extent, vector_width, hw.sm_count)` to fill the GPU, preferring `HeldRow` when `prepare()` succeeds within the non-spilling register budget and seamlessly selecting `Streaming` when rows or live sets exceed it.

**Alternatives considered:**
- *Always `HeldRow` (decline long rows to native plans)*: Rejected. Long rows (`D >= 8192`) and multi-input bodies (`rmsnorm_dx` at `D = 4096+`) are common in real models and must stay on the ecosystem path.
- *Always streaming (never `HeldRow`)*: Rejected. For short-to-medium rows (`D <= 4096`), Triton holds rows in registers/SRAM and achieves near-peak 1× global read bandwidth; a streaming-only kernel would double global reads and lose to Triton.
- *Hardcoding `HeldRow` into the semantic IR*: Rejected. Retention is a physical optimization that depends on target register file size, warp occupancy, and live-value byte width, not computation semantics.

### Decision 4: Reuse of `fusion.rs` & Seeded Multi-Stage Replay in `cubecl_torch/native/bridge`

**Choice:** Extend `cubecl_torch/native/bridge/src/fusion.rs` and `cubecl_stage0::replay` rather than writing a second IR emitter:

- **`RecordedBuffer` & aliasing**: Build a single `SequenceArg<RecordedBuffer>` across all stages (`Stage0`, `PerOuter`, `Stage1`), using `BufferArg::alias` for any buffer touched by more than one stage so CUDA never sees duplicate `__restrict__` pointers.
- **`CoordMapping`**: Reuse `decode_line_lanes` (with hoisted `u32` outer-axis division/remainder) for both Pass 1 and Pass 2 line indexing, plus a row-only `CoordMapping` (`scalar_axes: [None]`) for `PerOuter`.
- **Seeded `replay::emit`**: Add an entry point `emit_with_seeds(scope, ops, arrays, linear, scalars, seeds: &HashMap<String, IrValue>, requested: &[String]) -> Result<Vec<IrValue>, Error>` so:
  - `Stage0` evaluates the producer slice and returns `[reduction_input, live_slot_0, ..., live_slot_{M-1}]`.
  - `PerOuter` is seeded with `{reduction_id: reduced_scalar}` (plus any depth-0 `Outer` ops), executes `"outer"` stores guarded by the row leader, and returns `OuterLive` scalars for broadcast.
  - `Stage1` is seeded with `OuterLive` scalars and (in `HeldRow` mode) `{live_id_m: held_slot_m}` (or in `Streaming` mode, replays the defining sub-DAG of `ElementLive(0 -> 1)` from `arrays`) and emits all `"reduction"` stores.
- **Generic C FFI & Python integration**:
  - Add `bridge_composed_reduce_candidates` and `bridge_composed_reduce_launch` to `cubecl_torch/native/bridge/src/lib.rs` and `cubecl_torch/runtime/bridge.py`, preserving all `runtime-bridge` invariants (`ContextGuard`, `CallerAllocator`, `with_fp_compilation`, `with_static_sizes`, CUDA graph capture, free-threaded concurrency).
  - Add strategy `COMPOSED_REDUCE` in `cubecl_torch/inductor/legality.py`, reusing the exact generic `_evaluate_cubek_entries` pipeline (applicability, `prepared_group` deduplication, qualification gate, opaque candidate pinning, and `CUBEK_RULE` for dynamic shapes).

**Alternatives considered:**
- *Separate custom CubeCL codegen for composed reductions*: Rejected. Duplicates `replay.rs` op semantics, numerics policy (`div_rn`, `fma`, casts), and `fusion.rs` coordinate decoding, risking subtle semantic divergence.

### Decision 5: Layout Agreement Across Producer and Consumer Regions

**Choice:** Extend `cubecl_torch/inductor/operand_layout.py` with `composed_operand_layout(loads, reduction_stores)`:
- Collect layouts from all full-domain loads (`outer` and `reduction` both non-broadcast) across **both** `PerElement(0)` and `PerElement(1)` AND all `"reduction"`-scope stores (using `load_layout` on store indices as well).
- Outer-broadcast loads (`outer.strides == 0`, e.g. `w[r]`) and reduction-broadcast loads (`reduction.strides == 0`, e.g. `rstd[x]`) are permitted without constraining the primary full-domain layout, as long as their indices are decodable by `replay::emit`.
- If all full-domain loads and reduction-scope stores agree on a non-overlapping layout (normalized dims/strides), pass that exact `Geometry` to CubeK; if any disagree, refuse with a rejection naming the disagreeing layouts rather than picking one arbitrarily.
- Milestone 1 supports contiguous (`stride == 1`) reduction axes directly in `HeldRow` and `Streaming` routines; non-contiguous reduction axes pass their real `Geometry` to CubeK and are served if CubeK prepares a strided composed routine or declined cleanly by CubeK's `prepare()` (never silently reinterpreted as contiguous).

### Decision 6: Extension Seams for Multi-Reductions and Additional Monoids

The stage-DAG and CubeK composition traits are designed so follow-up capabilities extend rather than replace them:

| Future Capability | Semantic Stage-DAG Extension | CubeK Ecosystem Extension | Breaking Change? |
|---|---|---|---|
| **Other monoids (`max`, `min`, `prod`, `argmax`)** | Lift `reduction_type == "sum"` guard in `legality.py` | Already supported by `ReduceOperation` / `Monoid` / `ValuesReduceCarrierFamily` / `IndexedReduceCarrierFamily` | None |
| **Independent multi-reductions** (e.g., `sum(x)` + `sum(x^2)`) | Already grouped into one `Barrier(0)` with `R` reduction inputs | Tuple `Accumulable` carrier carrying `R` independent accumulators across the same balanced tree | None |
| **Coupled multi-reductions** (Welford `(count, mean, m2)`) | Already grouped into one `Barrier(0)` via `reduction_component` | `WelfordCarrier` implementing `Accumulable` with Chan's parallel merge as `Monoid` | None |
| **Dependent multi-reductions** (Softmax `max -> exp/sum -> div`, LayerNorm `sum -> sub/sq/sum -> norm`) | Already represented as `K = 2` stages (`PerElement(0) -> Barrier(0) -> PerOuter(0) -> PerElement(1) -> Barrier(1) -> PerOuter(1) -> PerElement(2)`) | Chain `K` passes over the same cooperative row-ownership driver; `HeldRow` persists or updates live slots across barriers (e.g., holding `d = x - mean` or `exp(x - m)`) | None |
| **Extreme-extent cross-cube composed reductions** | Unchanged semantic stage-DAG | Add a multi-launch workspace realization behind `ComposeCandidate` (partial reduction pass -> outer finalize -> consumer pass) | None |

## Risks / Trade-offs

- **[Register pressure & local-memory spills in `HeldRow` on multi-input bodies like `rmsnorm_dx`]** -> Mitigation: Compute exact live-slot byte width per element, narrow widened-cast live slots (e.g. hold `bf16` instead of `f32`), enforce conservative per-unit register budgets inside CubeK's `prepare()`, and inspect `ptxas`/`ncu` local-memory spill counters before qualifying any `HeldRow` configuration.
- **[Broadcast overhead when many outer-domain scalars cross `PerOuter -> Stage1`]** -> Mitigation: Broadcast only the minimal `OuterLive` cut actually read by `Stage1` (typically 1–2 scalars) via warp shuffle for plane/group ownership and compact shared memory for multi-plane cubes; fall back cleanly if `OuterLive` exceeds a bounded slot limit.
- **[Float32 numerical drift if sequential accumulation from `cubek-rms-norm` leaks into composed reductions]** -> Mitigation: Never reuse `HeldRow::load`'s `partial += ...` or `cube_groups`'s sequential `for p in 0..planes` sum; wire `Accumulable::across_row` and balanced plane-shuffle trees (`across_planes_scalar`/`across_planes_shuffle`) and enforce Triton's paired numerical band test with zero tolerance margins.
- **[Out-of-bounds reads or writes on uneven row extents (`D % vector_size != 0` or `D` not a multiple of cube width)]** -> Mitigation: Enforce explicit bounds checks on tail lines and partial lanes in both Pass 1 and Pass 2, and test uneven shapes (e.g. `D ∈ {37, 773, 1535, 3000}`) with exactness checks and Compute Sanitizer (`memcheck`).
- **[Duplicate `__restrict__` pointer aliasing when buffers are read in `Stage0` and read/written in `Stage1`]** -> Mitigation: Reuse `fusion.rs`'s single aliased `SequenceArg<RecordedBuffer>` table with `BufferArg::alias` across all stages and validate with in-place / shared-buffer unit tests.
- **[Host launch overhead or cold compile-time regressions]** -> Mitigation: Measure warm host time and cold first-call cost alongside `ncu` kernel-only and CUPTI complete-device execution on both RTX 3080 and RTX 3090; keep generated replay IR minimal (no dead ops in `Stage0`/`PerOuter`/`Stage1`).

## Migration Plan

1. **Ecosystem (`sources/cubek`)**: Implement shared balanced row-composition primitives (`HeldRow` generalized slots, cooperative `Unit`/`CubeGroups`/`Plane`/`Cube` drivers, `Streaming` counterparts, `ComposeCandidate`, `prepare`, `estimate`, and zero-tuning `select_by_rule`) with standalone Rust unit/CUDA tests.
2. **Bridge (`cubecl_torch/native/bridge`)**: Implement schema-3 stage-DAG analysis, seeded `replay::emit_with_seeds`, multi-stage `fusion.rs` adapters, and C FFI endpoints (`bridge_composed_reduce_candidates`, `bridge_composed_reduce_launch`).
3. **Python Backend (`cubecl_torch/runtime/bridge.py`, `cubecl_torch/inductor/`)**: Add `composed_operand_layout`, semantic admission for Milestone 1 composed reductions, generic `COMPOSED_REDUCE` candidate handling in `legality.py` (including `CUBEK_RULE` for dynamic shapes), and launch dispatch.
4. **Qualification & Gate**: Run exactness tests, CUDA graph / free-threaded concurrency tests, and paired Triton numerical-band + fixed-clock `ncu` + CUPTI + host/cold timing across RMSNorm forward, RMSNorm `dx`, and varied non-normalization workloads on RTX 3080 and RTX 3090. Admit qualified configurations via `cubek_qualification_reason`; record any unresolved gaps on beads.
5. **Rollback**: Legacy native reduction plans remain intact and unmodified; disabling `COMPOSED_REDUCE` admission in `legality.py` immediately restores prior selection behavior with zero impact on existing plans.
