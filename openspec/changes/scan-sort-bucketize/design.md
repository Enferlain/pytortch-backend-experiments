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
- `partial_accumulate` and `device_assert_async` (separate `core` stragglers).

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
    internally (preventing `int32` overflow when `out_int32=True` on large strided views), casting
    final `low` to `indexing_dtype` (`int32` or `int64`).
  - Guard every load with `0 <= mid < boundaries_size` and `0 <= addr < underlying_numel` (and for
    `sorter`: guard both the `sorter` read and the subsequent `boundaries` read at
    `boundary_indices + boundaries_stride * mid_idx`).
  - Promote `(values, bucket_upper_bound)` using PyTorch's `promote_types` rule before comparing
    (`right=True`: `>=`; `right=False`: `>`). If `values` is floating-point, set
    `is_above = is_above | (values != values)` so `NaN` queries always map to `boundaries_size`,
    matching pinned Inductor/Triton (`triton_helpers.py:540-618`).
- **Vectorization & tuning:** `bucketize` contains indirect loads; legality pins `vector_width == 1`
  and deterministic `scalar_pointwise` selection (`workgroup=(256, 1, 1)` or zero-tuning
  indirect-pointwise fast path), matching Triton's `AutotuneHint.ONE_ELEMENT_PER_THREAD`.

### Decision 3: `cubek-scan` algorithm, combine DAG replay, and decoupled-lookback `SplitScan`
- **Choice — Single-cube cooperative scan (`ScanMode::SingleCube`):**
  - Supports arbitrary tuple arity `K >= 1` (`K <= 4` initially, covering `cumsum`, `cumprod`,
    `logcumsumexp`, `cummax`/`cummin` `K=2`, and multi-tensor `associative_scan`), any supported
    dtype (`f16`/`bf16` upcast to `f32` when `codegen_upcast_to_fp32`, `f64`, signed/unsigned ints,
    `bool`), and arbitrary recorded pointwise `combine_fn` SSA DAG `(lhs_0..lhs_{K-1}, rhs_0..rhs_{K-1}) -> (out_0..out_{K-1})`.
  - Three-stage cooperative scan per tile (`TILE = cube_dim_x * elements_per_unit`, e.g. `256 * 4 = 1024`):
    1. **Prologue & thread-local sequential scan:** Each thread loads its `E` contiguous elements
       (`r = tile_base + tid * E + e`, guarded by `r < r_numel`), evaluates any fused prologue ops,
       and scans sequentially `acc = combine(acc, elem[e])` in registers (tracking `has_valid` so
       out-of-bounds lanes never poison the combine!).
    2. **Intra-plane Hillis-Steele inclusive scan:** For `delta in [1, 2, 4, 8, 16]`, shuffle up
       `(peer_valid, peer_vals)` via `plane::ShuffleUpOp`; when `lane >= delta && peer_valid`,
       combine strictly left-to-right `val = combine(peer_val, val)` (preserving non-commutative
       combine order!).
    3. **Cross-plane shared-memory prefix + tile carry:** Last lane of each plane writes
       `(plane_valid, plane_total)` to shared memory -> `sync_cube()` -> warp 0 scans the
       `num_planes` (`<= 32`) plane totals in-register via `ShuffleUpOp` and writes exclusive plane
       prefixes back -> `sync_cube()` -> each lane adds `(carry_prefix, plane_exclusive_prefix)`
       to its `E` local scanned elements, runs any fused epilogue ops (including `store`,
       `indirect_load`, `where`), and writes outputs!
  - **Looped multi-tile carry (`r_numel > TILE` and `num_splits == 1`):** Loops
    `tile_base = 0, TILE, 2*TILE, ...` maintaining `(carry_valid, carry_state)` in registers
    broadcast from the last valid plane total of the previous tile; `tile_base == 0` has
    `carry_valid = false` so uninitialized carry is never mixed in (no `NaN` carry poisoning).
- **Choice — Multi-block decoupled-lookback `SplitScan` (`ScanMode::SplitDecoupledLookback`):**
  - Used when Inductor emits `ir.SplitScan` (`K == 1`, 2-D `(x, r)`, `not deterministic`).
  - Matches Merrill & Garland / Triton's `TritonSplitScanKernel` (`triton_split_scan.py`):
    - Grid: `(ceil_div(r_numel, TILE), x_numel)` (`TILE = 1024`, `cube_dim = 256`, `E = 4`).
    - PyTorch-allocated zero-filled workspace on the launch stream (automatically zeroed by a
      recorded `torch.zeros` node on every CUDA graph replay!):
      - `<= 32-bit` payload: 1 `u64` per block packing `(flag: u32 in low 32b, payload_bits: u32 in high 32b)`
        — single atomic word (`flag: 0 = EMPTY, 1 = AGGREGATE, 2 = INCLUSIVE_PREFIX`).
      - `64-bit` payload (`f64`, `i64`): 3 `u64` words per block `[flag, aggregate_bits, inclusive_bits]`.
    - Synchronization protocol (correct on CUDA & HIP without relaxed-data races):
      - Compute block aggregate via tile scan's last valid element (identical left-to-right tree
        order per block!).
      - Thread 0 of block `b`:
        - If `b == 0`: write `inclusive_bits`, `sync_storage()` (`__threadfence()`), publish
          `atomicExch(&flag[0], 2)`.
        - If `b > 0`: write `aggregate_bits`, `sync_storage()`, publish `atomicExch(&flag[b], 1)`.
          Then look back `prev = b - 1` down to `0`: spin on `AtomicLoadOp(&flag[prev])` until
          `!= 0`, execute `sync_storage()` (acquire fence before reading payload for 64-bit),
          read `aggregate_bits` (if `flag == 1`) or `inclusive_bits` (if `flag == 2`), combine
          strictly left-to-right `exclusive_prefix = combine(prev_val, exclusive_prefix)` (with
          `prefix_valid` guard), stopping on the first `flag == 2`. Then compute
          `my_inclusive = combine(exclusive_prefix, my_aggregate)`, store `inclusive_bits`,
          `sync_storage()`, publish `atomicExch(&flag[b], 2)`.
      - Broadcast `exclusive_prefix` via shared memory + `sync_cube()` to all threads in block `b`,
        combine `(exclusive_prefix, local_scan[e])` when `b > 0`, and run fused epilogue
        (e.g. `masked_scatter`: `prefix - 1` -> bounds-checked `_unsafe_masked_index` -> `where` -> store)!
  - **Alternative considered:** Three-pass block-reduce / block-scan / block-add. Rejected as the
    primary `SplitScan` path because it requires 2–3 kernel launches + global intermediate traffic,
    cannot fuse `masked_scatter` into one pass, and loses 1.5–2× to Triton's single-pass decoupled
    lookback on memory-bound 1-D `cumsum` and `masked_scatter`.
- **Upcasting & `combine_fn` fidelity:**
  - Record `combine_fn` inside `CubeCLKernel.scan()` by invoking `combine_fn(lhs_vars, rhs_vars)`
    in a scoped sub-recorder (reusing `CubeCLKernel.emit()` SSA ops!). Upcast `fp16`/`bf16` inputs
    to `fp32` when `config.triton.codegen_upcast_to_fp32` is True, matching Triton.
  - Refuse `ops.scan` inside `ops.masked` (`UnsupportedCubeCL`), matching Triton's assertion.
  - Preserve `SplitScan` non-fusion with reductions (already enforced by `simd.py:2077-2085`).

### Decision 4: `cubek-sort` warp-shuffle + shared-memory bitonic `(value, index)` sort
- **Choice:** Persistent single-cube cooperative bitonic merge-sort over power-of-two `P = next_pow2(r_numel)`:
  - **Regime A (`P <= 32`):** 1 warp (`cube_dim = 32`), 100% in registers using `plane::ShuffleXorOp`
    for all stages `stride = 1, 2, 4, 8, 16` — zero shared memory, zero `sync_cube()`!
  - **Regime B (`32 < P <= 1024`, covers 100% of default `max_rblock = 512`):** `cube_dim = P / 2`
    (or `min(P, 512)` with `2` elements/thread):
    - Stages with `stride < 32` execute in registers via `plane::ShuffleXorOp` (no shared memory,
      no barrier between sub-warp stages!).
    - Stages with `stride >= 32` exchange via shared memory (`vals_smem[P]`, `idxs_smem[P]`) with
      `sync_cube()`.
  - **Regime C (`1024 < P <= 16384`, under `decompose_sort_ops = True`):** `cube_dim = 256` or `512`,
    `E = P / cube_dim` elements per thread in shared memory (`vals_smem[P]`, `idxs_smem[P]`), checked
    against the device's `max_shared_memory_bytes` (refusing cleanly with `UnsupportedCubeCL` if
    `P * (sizeof(val) + sizeof(idx))` exceeds device shared-memory limit, e.g. `f64` at `P = 16384`
    needs `192 KiB` > Ampere's `48 KiB` static / `99 KiB` dynamic limit!).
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
- **Upcasting:** Match Triton (`codegen/triton.py:6482`) — load `f16`/`bf16` values (preserving
  original bits for output or upcasting to `f32` for compare and casting back identically to Triton;
  wait: storing `f16`/`bf16` raw bits in shared memory also halves smem footprint while comparing
  in `f32`, preserving exact input bit patterns including NaN payloads!).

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

- **[Risk] Decoupled-lookback `SplitScan` deadlock on pathological occupancy or missing memory fence** →
  Mitigation: Always emit explicit `sync_storage()` (`__threadfence()`) between payload store and
  atomic flag publish (release) AND after spinning on `AtomicLoadOp` before reading 64-bit payload
  (acquire), keep register/smem footprint lean (`256` threads, minimal smem) so blocks stay
  resident, and stress-test under Compute Sanitizer (`memcheck`/`racecheck`), multi-million-element
  `masked_scatter`, and 20-replay CUDA graph capture on both RTX 3080 and RTX 3090.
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
