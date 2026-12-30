# Proposal

## Why

The CubeCL Inductor backend now covers pointwise math, reductions (including Welford, arg*, multi-dim, indirect, and online softmax), RNG, in-place mutations/scatter, and CUDA graph capture, but still lacks the entire `scan` coverage family (Bead `4x9.13`: `bucketize`/`BUCKETIZE`, `scan`/`SCAN`/`TUPLE_REDUCTION`, and `sort`/`SORT`). Because `SCAN` is missing, Inductor falls back to ATen `cumsum` for `masked_scatter` — leaving `masked_scatter` 1.5–1.9× slower than Triton with 4× peak memory (16 MiB vs 4 MiB) — and cannot compile `cumsum`, `cumprod`, `logcumsumexp`, `cummax`, `cummin`, `associative_scan`, `bucketize`, `searchsorted`, or `sort`/`topk`/`median`/`mode` natively on CubeCL.

## What Changes

- **Checkpoint 1 — `bucketize` (`ops.bucketize`, `BackendFeature.BUCKETIZE`):**
  - Advertise `BackendFeature.BUCKETIZE` in `CubeCLScheduling` and lower `ops.bucketize` (`torch.bucketize`, `torch.searchsorted`, optional `sorter`, 1-D and N-D `boundaries`, `right=False`/`True`, `int32`/`int64` outputs, mixed dtypes, NaN-to-end semantics, dynamic shapes) as a lockstep binary-search semantic op inside `cubecl_torch` pointwise kernels (`inductor/{admission,codegen}`, `compiler/`, `native/src/semantic/`).
- **Checkpoint 2 — `scan` & `TUPLE_REDUCTION` (`ops.scan`, `BackendFeature.SCAN`, `BackendFeature.TUPLE_REDUCTION`, `SplitScan`):**
  - Build a reusable `sources/cubek/crates/cubek-scan` crate providing:
    1. Single-cube cooperative inclusive scan (thread-local sequential scan + intra-plane `ShuffleUpOp` Hillis-Steele scan + preceding-thread exclusive prefix + shared-memory cross-plane prefix with inter-tile reuse barriers + looped multi-tile carry) supporting pure associative `combine_fn` SSA DAGs over `K in 1..=4` heterogeneous-dtype tuple elements (`cumsum`, `cumprod`, `logcumsumexp`, `cummax`, `cummin`, `associative_scan`) and fused prologue/epilogue replay without materializing intermediates.
    2. Forward-progress-safe single-pass decoupled-lookback multi-block `SplitScan` (Merrill & Garland dynamic logical tile ID assignment via per-row atomic tile counter, single-word packed `<=32b` atomics, verified device-scoped release/acquire `64b` workspace ordering on CUDA `sm_70+`, and a safe multi-pass fallback for targets lacking decoupled-lookback guarantees) for single-output long scans (`K == 1`, 2-D `(x, r)`), fusing `masked_scatter`'s prefix sum directly with lazy `_unsafe_masked_index` + `where` into one kernel.
  - Wire `cubek-scan` through `cubecl_torch/native/bridge` and `cubecl_torch/inductor/` (advertising `BackendFeature.SCAN` and `BackendFeature.TUPLE_REDUCTION`, recording scan combine subgraphs, supporting prologue/epilogue fusion and CUDA graph capture).
- **Checkpoint 3 — `sort` (`ops.sort`, `BackendFeature.SORT`), Dual-GPU Qualification & Regression Gates:**
  - Build a reusable `sources/cubek/crates/cubek-sort` crate providing persistent cooperative `(value, index)` bitonic merge-sort (in-register `ShuffleXorOp` warp stages for `stride < 32` + shared-memory stages for `stride >= 32`, supporting both default `max_rblock <= 512` with `int16` indices and `decompose_sort_ops=True` up to `16384` with `int32` indices, enabling `sort`, `topk`, `kthvalue`, `median`, `mode`) with exact pinned Inductor/PyTorch padding, NaN-highest, stability, and bitwise-swap semantics.
  - Wire `cubek-sort` through `cubecl_torch/native/bridge` and `cubecl_torch/inductor/` (advertising `BackendFeature.SORT`).
  - Qualify `bucketize`, `scan` (including fused `masked_scatter` VRAM/latency closure), and `sort` on RTX 3080 and RTX 3090 against Inductor+Triton under GIL-free 3.14t execution and CUDA graph capture, and update `coverage_inventory.{py,md}`, `sources/NOTES.md`, `docs/architecture.md`, and `cubecl_torch/README.md`.

## Capabilities

### New Capabilities
- `scan-sort-bucketize`: End-to-end Inductor `bucketize`, single-cube & decoupled-lookback `scan` (including `TUPLE_REDUCTION` tuple scans and fused `masked_scatter`), and persistent cooperative bitonic `sort`, with ecosystem `cubek-scan` / `cubek-sort` crates, exact NaN/tie-breaking/padding/upcast contracts, CUDA graph compatibility, and dual-GPU qualification against Inductor+Triton.

### Modified Capabilities
- `runtime-bridge`: Extend the in-process runtime bridge to compile, cache, validate, and launch `cubek-scan` (single-cube and workspace-backed decoupled-lookback split-scan) and `cubek-sort` kernels under the existing PyTorch memory, stream, graph-capture, free-threaded, and unified validation contracts.

## Impact

- **Ecosystem (`sources/cubecl`, `sources/cubek`):** Verified device-scoped release/acquire atomic load/store lowering in `sources/cubecl` (CUDA `sm_70+` / HIP) plus new workspace crates `sources/cubek/crates/cubek-scan` and `sources/cubek/crates/cubek-sort` (registered in `sources/cubek/Cargo.toml`, pushed to `Enferlain/cubecl` and `Enferlain/cubek` on completion).
- **Native compiler & bridge (`cubecl_torch/native/`):** Pointwise `bucketize` semantic validation & emission in `native/src/semantic/{validate,emit}.rs`; new `scan_ffi` / `sort_ffi` modules in `native/bridge/src/`.
- **Python runtime, compiler & Inductor (`cubecl_torch/{runtime,compiler,inductor}/`):** `bucketize` pointwise op + indirect-buffer metadata; `Scan`/`SplitScan`/`Sort` admission, codegen, bridge dispatch, and unified validation; `BackendFeature.{BUCKETIZE,SCAN,TUPLE_REDUCTION,SORT}` advertised in `CubeCLScheduling`.
- **Testing & Docs:** New targeted suites (`test_bucketize.py`, `test_scan.py`, `test_sort.py`), dual-GPU qualification under `cubecl_torch/testing/results/scan-sort-bucketize/`, and refreshed `coverage_inventory.{py,md}`, `sources/NOTES.md`, `docs/architecture.md`, and `cubecl_torch/README.md`.
