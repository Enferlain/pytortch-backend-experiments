# Design

## Context

See [proposal.md](proposal.md) for motivation and bead `4x9.13` scope.

Audit of pinned PyTorch Inductor (`.venv/python-deps/torch/_inductor/`), Triton
(`.stage0-sources/triton/`), and our local CubeCL/CubeK trees (`sources/cubecl`, `sources/cubek`)
established four architectural facts:

1. **CubeCL already lowers every GPU warp/atomic/fence primitive needed:**
   - `plane::ShuffleUpOp` (`__shfl_up_sync`), `plane::ShuffleXorOp` (`__shfl_xor_sync`),
     `plane::BroadcastOp` / `plane::ShuffleOp` (`__shfl_sync`),
   - `AtomicLoadOp` (`volatile` / `ld.relaxed.sys`), `AtomicExchangeOp` (`atomicExch`),
     `AtomicCompareExchangeWeakOp` (`atomicCAS`), and `SyncScope::Device` (`__threadfence()`).
2. **`ops.bucketize` is a pure pointwise `OpsHandler` op** (no dedicated IR node): Inductor emits
   it inside `Pointwise.create` with named strided `boundaries` and optional `sorter` buffers
   (`StarDep`), calling `result.realize()` to avoid duplicating binary search across broadcasts.
3. **`ops.scan` (`ir.Scan` / `ir.SplitScan`)** carries an arbitrary associative `combine_fn` over
   `K >= 1` tuple elements, allows fused pointwise prologues AND consumers in the same loop body
   (`simd.py:2283` excludes `ir.Scan` from `not_ready_yet_nodes`), and uses `SplitScan` for long
   single-output (`K == 1`) 2-D `(x, r)` scans (including `masked_scatter`'s `mask.cumsum(0) - 1`).
4. **`ops.sort` (`ir.Sort`)** is always persistent over a single row block (`max_rblock = 512`,
   `int16` indices by default; up to `16384` with `int32` indices under
   `config.triton.decompose_sort_ops = True`), sorting a 2-tuple `(values, indices)` with exact
   padding-to-end, NaN-highest, stability, and bitwise-swap rules (unlike plain `tl.sort`, which
   mishandles NaNs and lacks index payloads).

## Goals / Non-Goals

**Goals:**
- Move **toward** `docs/architecture.md` by placing reusable GPU scan and sort algorithms in
  `sources/cubek` (`cubek-scan` and `cubek-sort`), driven in-process through `native/bridge/`
  via prepared launch handles and zero-tuning deterministic configuration selection (no runtime
  autotuning).
- Keep `bucketize` cleanly inside the existing pointwise semantic layer (`native/src/semantic/`)
  because it is a per-thread lockstep binary search with no cooperative cube communication.
- Close the `masked_scatter` prefix-sum fusion gap from `4x9.12` (4× peak memory, 1.5–1.9× latency
  vs Triton) by fusing `SplitScan` with `_unsafe_masked_index` + `where` into one single-pass
  decoupled-lookback kernel.
- Preserve 100% compatibility with CUDA graph capture (`mode="reduce-overhead"` and manual),
  GIL-free CPython 3.14t, dynamic shapes, `fallback="graceful"`, and existing 336/336 manifest
  artifacts (zero regressions to untouched kernels).

**Non-Goals:**
- Deterministic scatter backward (`fm5`, separate bead — though `cubek-sort` and `cubek-scan`
  provide the underlying primitives when `fm5` is tackled).
- Reverse scan (`reverse=True` is not emitted by pinned Inductor's `ops.scan`; `associative_scan`
  handles reverse via flip-scan-flip in Python before `ops.scan`).
- Multi-block global radix sort (Inductor's `ops.sort` is strictly single-block persistent, falling
  back to ATen CUB radix sort for larger non-persistent sorts).
- **Platform & synchronization requirements:** `cubek-scan`'s decoupled-lookback `SplitScan`
  relies on dynamic logical tile ID assignment (for guaranteed forward progress) and explicit
  device-scoped release/acquire ordering for 64-bit split status words. Targets lacking guaranteed
  resident CTA forward progress or device-scoped release/acquire atomics are explicitly gated off
  from decoupled lookback and routed to a safe multi-pass scan realization (or refused cleanly).

## Decisions

### Decision 1: Ecosystem placement — `sources/cubek/crates/{cubek-scan,cubek-sort}` + pointwise `bucketize`
- **Choice:**
  - `bucketize`: pointwise semantic op (`op: "bucketize"`) in `cubecl_torch/inductor/{admission,codegen}`,
    `cubecl_torch/compiler/`, and `cubecl_torch/native/src/semantic/{validate,emit}.rs`, reusing the
    frozen pointwise scalar path (`vector_width == 1`, matching Triton's `ONE_ELEMENT_PER_THREAD`).
  - `scan`: new workspace crate `sources/cubek/crates/cubek-scan` providing generic `ScanProblem`,
    `ScanBlueprint` / deterministic `select_blueprint(hw, problem)`, single-cube cooperative scan
    (persistent + looped multi-tile carry), and decoupled-lookback `SplitScan`, driven via
    `cubecl_torch/native/bridge/src/scan/` (`scan_ffi.rs`).
  - `sort`: new workspace crate `sources/cubek/crates/cubek-sort` providing generic `SortProblem`,
    `SortBlueprint`, and persistent cooperative warp-shuffle + shared-memory bitonic `(value, index)`
    sort, driven via `cubecl_torch/native/bridge/src/sort/` (`sort_ffi.rs`).
- **Why (CubeK first):** `sources/cubek` organizes each algorithmic family as its own crate
  (`cubek-reduce`, `cubek-fft`, `cubek-pool`, `cubek-random`). Burn's `burn-cubecl` `cumulative_op`
  was audited and rejected because it runs a naive 1-thread-per-row serial loop (unusable for long
  rows or `masked_scatter`). Putting cooperative scan and bitonic sort in `sources/cubek` keeps
  physical GPU scheduling in the ecosystem and avoids expanding the frozen native descriptor catalog.
- **Alternative considered:** Adding scan/sort to `native/src/` descriptor compiler. Rejected
  because `docs/architecture.md` freezes the native descriptor catalog for cooperative algorithms;
  only pointwise `bucketize` (which has zero cooperative topology) belongs there.

### Decision 2: `bucketize` exact semantics and 64-bit address safety
- **Choice:** Lower `ops.bucketize` with:
  - Explicit `boundaries` read-only buffer slot (`StarDep`) + optional `sorter` read-only buffer slot,
    carrying `boundaries_size`, `boundaries_storage_numel`, `boundaries_stride`, and optional
    `sorter_stride` as standard semantic index `Expr`s (supporting static and dynamic shapes).
  - Uniform lockstep loop: `full_range = boundaries_size + 1; while full_range > 1 { ... full_range = (full_range + 1) / 2 }`
    so all lanes execute `ceil(log2(N + 1))` iterations with zero warp divergence; returns `0` when
    `boundaries_size == 0`.
  - Compute `mid`, `low`, `high`, and `mid * stride + boundary_indices` in **signed `int64`**
    internally (with wrapping 64-bit address arithmetic preventing signed-overflow UB and `int32`
    overflow in `mid * stride` when `out_int32=True`; note Inductor itself passes
    `boundary_indices`/`sorter_indices` in `index_dtype`), casting final `low` to `indexing_dtype`
    (`int32` or `int64`).
  - Guard every load with `0 <= mid < boundaries_size` and `0 <= addr < underlying_numel`. For
    `sorter`: first guard the `sorter` read (`0 <= mid < boundaries_size` and
    `0 <= sorter_addr < sorter_storage_numel`), then check the logical sorter index bounds
    `0 <= mid_idx < boundaries_size` AND `0 <= bound_addr < boundaries_storage_numel` before
    loading `boundaries` (preventing OOB reads on malformed `sorter` inputs).
  - Enforce `INT32` output range safety when `indexing_dtype == torch.int32`: refuse (or guard at
    launch) `boundaries_size > 2^31 - 1`, since the returned bucket index lies in `[0, boundaries_size]`
    and must be representable in signed `int32`.
  - Promote `(values, bucket_upper_bound)` using PyTorch's `promote_types` rule before comparing
    (`right=True`: `>=`; `right=False`: `>`). If `values` is floating-point, set
    `is_above = is_above | (values != values)` so `NaN` queries always map to `boundaries_size`,
    matching pinned Inductor/Triton (`triton_helpers.py:540-618`).
- **Vectorization & tuning:** `bucketize` contains indirect loads; legality pins `vector_width == 1`
  and deterministic `scalar_pointwise` selection (`workgroup=(256, 1, 1)` or zero-tuning
  indirect-pointwise fast path), matching Triton's `AutotuneHint.ONE_ELEMENT_PER_THREAD`.

### Decision 3: `cubek-scan` algorithm, exact prefix composition (F03), dynamic tile forward progress (F01), and memory model (F02)
- **Choice — Single-cube cooperative scan (`ScanMode::SingleCube`):**
  - Supports tuple arity `K in 1..=4` with **heterogeneous component dtypes** `(T_0, ..., T_{K-1})`
    (covering `cumsum`, `cumprod`, `logcumsumexp`, heterogeneous `(val, int64)` `cummax`/`cummin`,
    and up to 4-tensor `associative_scan`; `K > 4` is refused cleanly with `UnsupportedCubeCL`).
  - `combine_fn` must be a **pure, side-effect-free pointwise SSA DAG** over `(lhs_0..lhs_{K-1}, rhs_0..rhs_{K-1}) -> (out_0..out_{K-1})`
    (refusing RNG, atomics, stores, or indirect loads inside `combine_fn`). Integer combine ops
    (`add`, `mul`, `sub`, etc.) preserve existing UB-free `2^width` modular wrapping semantics.
  - Define left-to-right optional-validity combine helper `combine_opt((va, a), (vb, b))`: returns
    `(true, combine(a, b))` if `va && vb`, `(true, a)` if `va && !vb`, `(true, b)` if `!va && vb`,
    and `(false, undef)` if `!va && !vb`.
  - Exact four-stage cooperative scan per tile (`TILE = cube_dim_x * E`, hardware plane width `W`,
    `num_planes = cube_dim_x / W`):
    1. **Prologue & thread-local sequential scan:** Each thread loads its `E` contiguous elements
       (`r = tile_base + tid * E + e`, guarded by `r < r_numel`), evaluates any fused prologue ops,
       and scans sequentially `local[e] = combine_opt(local[e - 1], elem[e])` in registers
       (tracking validity so out-of-bounds lanes never poison the combine). Thread total is
       `thread_total = local[E - 1]`.
    2. **Intra-plane Hillis-Steele inclusive scan & preceding-thread exclusive prefix (F03):**
       Starting from `plane_incl = thread_total`, for `delta = 1, 2, ..., W / 2`, shuffle up
       `peer = plane_shuffle_up(plane_incl, delta)` and update when `lane >= delta`:
       `plane_incl = combine_opt(peer, plane_incl)` (strictly left-to-right order). Then compute
       the **exclusive prefix of preceding threads within the same plane**:
       `thread_excl = plane_shuffle_up(plane_incl, 1)` with `thread_excl.valid = (lane > 0) && thread_excl.valid`.
    3. **Cross-plane shared-memory prefix & explicit inter-tile reuse barriers (F03):**
       - Last lane of each plane (`lane == W - 1`) writes `plane_incl` to `plane_totals_smem[plane_id]`.
       - **Barrier 1 (`sync_cube()`):** ensures all `plane_totals_smem` writes are visible to plane 0.
       - Plane 0 (`plane_id == 0`, `lane < num_planes`) loads `plane_totals_smem[lane]`, runs an
         intra-plane Hillis-Steele inclusive scan across `0..num_planes-1`, writes the exclusive
         plane prefix (`plane_excl_smem[lane]`, invalid for `lane == 0`) AND (from lane
         `num_planes - 1`) writes `tile_total_smem` for the next tile's carry.
       - **Barrier 2 (`sync_cube()`):** ensures `plane_excl_smem` and `tile_total_smem` are visible
         to all threads.
       - Every thread reads `plane_excl = plane_excl_smem[plane_id]` and (when looping to another
         tile) reads `tile_total = tile_total_smem`.
       - **Barrier 3 (`sync_cube()`, before any next-tile loop iteration):** ensures all threads
         have finished reading `plane_excl_smem` / `tile_total_smem` before the next tile overwrites
         shared memory.
    4. **Ordered final composition & fused epilogue (F03):**
       For every valid local element `e in 0..E-1`:
       - `row_prefix = combine_opt(prev_tile_carry, plane_excl)`
       - `full_thread_prefix = combine_opt(row_prefix, thread_excl)`
       - `out[e] = combine_opt(full_thread_prefix, local[e])`
       Then evaluate any fused epilogue ops (preserving lazy `masked` / `_unsafe_masked_index`
       predication and existing write/aliasing/confinement safety) and store outputs.
  - **Looped multi-tile carry (`r_numel > TILE` and `num_splits == 1`):** Loops
    `tile_base = 0, TILE, 2*TILE, ...` updating `prev_tile_carry = combine_opt(prev_tile_carry, tile_total)`
    after Barrier 3; `tile_base == 0` starts with `prev_tile_carry.valid = false` so uninitialized
    carry is never mixed in.
- **Choice — Multi-block `SplitScan` with dynamic logical tile assignment (F01) & explicit memory model (F02):**
  - Used when Inductor emits `ir.SplitScan` (`K == 1`, 2-D `(x, r)`, `not deterministic`).
  - **Forward-progress mechanism (F01 — Merrill & Garland / CUB dynamic logical tile ID):**
    Static `blockIdx.x` lookback is **NOT** used because CUDA does not guarantee lower `blockIdx.x`
    CTAs are scheduled before higher ones, allowing resident successors to deadlock waiting on
    unscheduled predecessors. Instead, the PyTorch-allocated zero-filled workspace includes one
    `u32` atomic tile counter `tile_counter[row]` per outer row:
    - On CTA entry, thread 0 executes `tile_id = atomicAdd(&tile_counter[row], 1u)` and broadcasts
      `tile_id` to all threads in the CTA via shared memory + `sync_cube()`.
    - Because logical tile IDs `0, 1, 2, ...` are assigned strictly in resident-arrival order,
      every logical predecessor `0 .. tile_id - 1` is already resident on an SM before `tile_id`
      begins lookback, establishing forward progress under CUDA/HIP independent thread scheduling
      without relying on CTA scheduling order or occupancy heuristics.
    - **Safe multi-pass fallback (`ScanMode::MultiPass`):** Targets lacking guaranteed resident-CTA
      forward progress or verified device-scoped release/acquire atomics (e.g., Metal/wgpu or
      non-CUDA/HIP targets) are explicitly gated off from `SplitDecoupledLookback` and use a
      deadlock-free 3-pass block-reduce -> block-scan -> block-add realization (or refuse cleanly
      if fused epilogue cannot be split).
  - **Explicit memory-model contract for workspace publication (F02):**
    - **`<= 32-bit` packed single-word format:** One `Atomic<u64>` word per logical tile packs
      `(flag: u32 in low 32b, payload_bits: u32 in high 32b)` (`flag: 0 = EMPTY, 1 = AGGREGATE, 2 = INCLUSIVE`).
      Both publication and observation access this **single 64-bit word atomically** so flag and
      payload are always observed consistently from the same atomic load with zero tearing and no
      cross-word ordering dependency.
    - **`64-bit` split-word format (`f64`, `i64`):** Three `u64` words per logical tile
      `[flag: Atomic<u64>, aggregate_bits: u64, inclusive_bits: u64]`. Because payload and flag
      occupy separate words, publication MUST use **device-scoped release** semantics (payload
      store ordered before flag publication) and observation MUST use **device-scoped acquire**
      semantics (flag load ordered before payload load) at compatible GPU scope.
    - **CubeCL ecosystem lowering verification (F02):** Current `sources/cubecl` `AtomicLoadOp`
      emits `volatile` (`ld.relaxed.sys` on CUDA, `__hip_atomic_load(__ATOMIC_RELAXED)` on HIP)
      and `AtomicExchangeOp` emits relaxed `atomicExch`. For Checkpoint 2 we will explicitly extend
      CubeCL's CUDA/HIP atomic/memory-order support (or emit verified `sm_70+` device-scoped
      `st.release.gpu.u64` / `ld.acquire.gpu.u64` on CUDA and `__hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT)`
      / `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)` on HIP, plus a PTX
      unit test asserting the exact acquire/release instructions!) and gate `SplitDecoupledLookback`
      strictly to CUDA `sm_70+` (and HIP once verified) rather than assuming portable release/acquire
      from relaxed `volatile` loads.
  - **Workspace CUDA-graph safety & lazy `masked_scatter` preservation:**
    - Both `tile_counter[row]` and the per-tile status descriptors live in one PyTorch-allocated
      zero-filled workspace (`torch.zeros` on the launch stream, recording a zero-fill node into
      any captured CUDA graph on every replay).
    - Inside fused `masked_scatter` epilogues, `_unsafe_masked_index` remains strictly lazy
      (predicated on `mask == true`, preserving all-False empty-source safety and insufficient-source
      device traps from `4x9.12`) and all writable buffers preserve existing `read_write` /
      `partial_write` aliasing, injectivity, and confinement checks.
- **Upcasting & `combine_fn` fidelity:**
  - Record `combine_fn` inside `CubeCLKernel.scan()` by invoking `combine_fn(lhs_vars, rhs_vars)`
    in a scoped sub-recorder (reusing `CubeCLKernel.emit()` SSA ops). Upcast `fp16`/`bf16` inputs
    to `fp32` when `config.triton.codegen_upcast_to_fp32` is True, matching Triton.
  - Refuse `ops.scan` inside `ops.masked` (`UnsupportedCubeCL`), matching Triton's assertion.
  - Preserve `SplitScan` non-fusion with reductions (already enforced by `simd.py:2077-2085`).

### Decision 4: `cubek-sort` ownership-derived bitonic `(value, index)` sort (F04)
- **Choice:** Persistent single-cube cooperative bitonic merge-sort over power-of-two
  `P = next_pow2(r_numel)`, parameterized by hardware plane width `W` (`plane_dim`, e.g. `32` on
  NVIDIA, `32`/`64` on AMD) and power-of-two per-thread ownership `E = P / cube_dim`:
  - **Explicit logical-position-to-thread/register ownership (F04):**
    Use contiguous blocked per-thread ownership: logical position `pos(tid, e) = tid * E + e`
    for `tid in 0..cube_dim-1`, `e in 0..E-1` (where `E = 2^m >= 1` and `W = 2^w`). Because
    `P`, `cube_dim`, `E`, and `W` are all powers of two, bitonic XOR partner `pos ^ stride`
    partitions cleanly into three exact regimes derived directly from `(E, W)`:
    1. **Register-local (`stride < E`):** `(tid * E + e) ^ stride == tid * E + (e ^ stride)`. Both
       partners live in the **same thread's registers** -> pure register-local compare-exchange
       over pairs `(e, e ^ stride)` (zero shuffles, zero shared memory, zero barriers).
    2. **Intra-plane (`E <= stride < E * W`):** `lane_xor = stride / E` (`1 <= lane_xor < W`), so
       `(tid * E + e) ^ stride == (tid ^ lane_xor) * E + e`. Partner lives in thread
       `tid ^ lane_xor` within the **same plane** at the **same register index `e`** ->
       `plane::ShuffleXorOp(reg[e], lane_xor)` for each `e in 0..E-1` (zero shared memory, zero
       barriers).
    3. **Cross-plane (`stride >= E * W`):** Partner lives in a different plane (`tid ^ (stride / E)`
       crosses plane boundary) -> store to shared memory (`vals_smem[P]`, `idxs_smem[P]`,
       `valid_smem[P]`), `sync_cube()`, compare-exchange across `(pos, pos ^ stride)`, `sync_cube()`.
  - **Blueprint sizing across regimes:**
    - `P <= W`: `cube_dim = P` (or `W` with `P` active), `E = 1` -> 100% intra-plane `ShuffleXorOp`,
      zero shared memory, zero barriers.
    - `W < P <= 1024` (covers 100% of default `max_rblock = 512`): `cube_dim = min(P, 256)` (or
      `512`), `E = P / cube_dim` (`1..4`) -> register-local for `stride < E`, `ShuffleXorOp` for
      `E <= stride < E * W`, shared memory only for `stride >= E * W`.
    - `1024 < P <= 16384` (`decompose_sort_ops = True`): `cube_dim = 256` or `512`, `E = P / cube_dim`,
      gated at legality/prepare time against `device.max_shared_memory_bytes` (refusing cleanly
      with `UnsupportedCubeCL` when `P * (sizeof(val_storage) + sizeof(idx) + padding)` exceeds
      the device shared-memory limit).
- **Exact pinned Inductor/PyTorch comparator (matching `triton_helpers.sort_with_index`):**
  - Each lane holds `(val_bits, idx, valid)` where `valid = (pos < r_numel)` (no reliance on sentinel
    `idx >= r_numel` overflowing `int16`!).
  - Comparing pair `(left, right)` with bitonic direction `ascending_pair`:
    1. **Padding guard (overrides direction!):** If `left_valid != right_valid`, valid ALWAYS comes
       first (`swap` iff `!left_valid && right_valid` — wait: careful! In bitonic sort, some
       sub-blocks sort descending and merge ascending! Putting invalid lanes to the end means
       treating `valid == false` as **strictly greater than every valid element** under the global
       ascending order, or strictly less under global descending order — wait: in `triton_helpers.py:878`,
       `cond` is computed in the global order FIRST, where `right_valid > left_valid` sets `cond = True`
       before `cond ^ flip`! Verify mathematically: if we define a total strict weak order `<_global`
       where every invalid element is `+_infinity_sentinel` (strictly AFTER every valid element in
       the final desired order — i.e., greatest in ascending AND least in descending — then in ANY
       bitonic stage with direction `flip`, `cond ^ flip` obeys a true total order and the bitonic
       zero-one principle GUARANTEES all valid elements come before all invalid elements at the end!).
       **CRITICAL CHECK:** Verify that in `triton_helpers.py:877-884`:
       ```python
       # triton_helpers:
       cond = (right_valid > left_valid) | ((right_valid == left_valid) & cond_val)
       swap = cond ^ flip
       ```
       YES!! Because `cond` means "`left` should come AFTER `right` in the final global order",
       `(!left_valid && right_valid)` sets `cond = True` (so invalid is always AFTER valid in the
       global order!), and `cond ^ flip` reverses the comparator consistently for descending
       bitonic sub-sequences! That satisfies the bitonic total-order invariant!
    2. **Value & NaN order (when both valid):**
       - `left_nan = (left != left)`, `right_nan = (right != right)`.
       - `descending=False`: `cond_val = (left > right) | (left_nan & ~right_nan)` (NaNs last).
       - `descending=True`: `cond_val = (left < right) | (right_nan & ~left_nan)` (NaNs first).
    3. **Stability tie-break (when `stable=True` and both valid):**
       - `eq = (left == right) | (left_nan & right_nan)` (note `-0.0 == +0.0` is True).
       - `cond_val = cond_val | (eq & (left_idx > right_idx))` (preserves original ascending index
         order for ties, including multiple NaNs and `-0.0`/`+0.0`!).
    4. **Bitwise swap:** Swap raw `val_bits`, `idx`, and `valid` conditionally without re-encoding
       floats, preserving exact NaN payloads and `-0.0` sign bits!
- **Upcasting:** Match Inductor/Triton's `get_computation_dtype` contract: through Inductor,
  `ops.load` upcasts `f16`/`bf16` to `f32` and `ops.store` converts back (matching Triton
  bit-for-bit, preserving `-0.0`/`+0.0` sign bits and stable NaN ordering while canonicalizing
  `f16`/`bf16` NaN payloads identically to Triton); direct bridge `sort` calls with raw
  `f16`/`bf16` value buffers keep raw bits in packed `u32` word lanes and upcast only inside
  `RecordedSortProgram::__expand_compare_after`, preserving exact `f16`/`bf16` NaN payloads as
  well. `f32` and `f64` preserve exact `-0.0` sign bits and NaN payloads in all modes.

### Decision 5: Bridge FFI, Prepared Handles, and Platform Independence
- **Bridge integration:** Add `scan_ffi.rs` and `sort_ffi.rs` to `cubecl_torch/native/bridge/src/`,
  reusing `bridge/cache.rs`, `bridge/device.rs`, prepared handle tables (bounded with lock-free
  reads and safe eviction), `bridge/src/composed/`'s recorded SSA expression evaluator (for
  prologue/epilogue/combine replay inside `cubek-scan` and `cubek-sort`), and Python's unified
  launch validator (`runtime/validation.py`).
- **Platform independence (per `runtime-bridge` spec):**
  - `cubek-scan` and `cubek-sort` use only CubeCL frontend intrinsics (`plane_shuffle_up`,
    `plane_shuffle_xor`, `sync_cube`, `sync_storage`, `Atomic::load`, `Atomic::swap`), which have
    direct counterparts on CUDA (`__shfl_up_sync`, `__shfl_xor_sync`, `__syncthreads`,
    `__threadfence`, `atomicExch`), HIP (`__shfl_up`, `__shfl_xor`, `__syncthreads`, `__threadfence`,
    `atomicExch`), and Metal/wgpu (subgroup shuffles + storage barriers; decoupled-lookback split
    scan requires forward-progress-capable device atomics on CUDA/HIP, while single-cube scan and
    bitonic sort are portable across all CubeCL backends).

## Risks / Trade-offs

- **[Risk] Decoupled-lookback `SplitScan` forward progress & memory ordering (F01, F02)** →
  Mitigation: Use Merrill & Garland dynamic logical tile ID assignment (`atomicAdd(&tile_counter[row], 1u)`)
  so predecessors are guaranteed resident before successors enter lookback; use single-word 64-bit
  atomic packing for `<= 32-bit` payloads and verified device-scoped `release`/`acquire` atomics
  in CubeCL for 64-bit split words (PTX-tested on `sm_70+`); gate targets without verified
  forward progress/acquire-release onto a safe multi-pass fallback; verify under Compute Sanitizer
  (`memcheck`/`racecheck`), multi-million-element `masked_scatter`, and 20-replay CUDA graph
  capture on both RTX 3080 and RTX 3090.
- **[Risk] `SplitScan` `f32` accumulation order differs from sequential `cumsum` on very long rows** →
  Mitigation: Match Triton's `SplitScan` block-level tree order and validate against both eager
  high-precision reference and Inductor+Triton (`welford`/scan-appropriate error bands, checking
  exact integer/bool results and Triton-band float results).
- **[Risk] Large `decompose_sort_ops=True` sorts exceeding Ampere shared memory (`f64` at `P=16384`)** →
  Mitigation: Compute exact shared-memory requirement `P * (sizeof(val_storage) + sizeof(idx) + padding)`
  at legality/prepare time against `device.max_shared_memory_bytes`; refuse cleanly with
  `UnsupportedCubeCL` (allowing graceful fallback to ATen) when exceeded.
- **[Risk] `ops.bucketize` mixed-dtype promotion or `int32` index overflow** →
  Mitigation: Always execute `bucketize` index math in signed `int64` before final cast to
  `indexing_dtype`, explicitly test mixed dtypes (`f32` vs `f64`, `i32` vs `i64`, `f16` vs `f32`,
  `i32` vs `f32`) and `out_int32=True` against eager and Triton.
- **[Risk] Advertising `BackendFeature.{BUCKETIZE,SCAN,TUPLE_REDUCTION,SORT}` altering any existing 336 corpus manifest case** →
  Mitigation: Verify `manifest_check check --jobs 6` after each checkpoint (none of the 168 Stage 5
  corpus cases use `bucketize`/`scan`/`sort`, so 336/336 must remain 0 diffs).
