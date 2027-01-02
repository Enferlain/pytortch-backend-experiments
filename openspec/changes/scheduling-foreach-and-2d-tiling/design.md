# Design

## Context

See `proposal.md` for motivation and RTX 3080 baseline measurements (`foreach-32`: 559.1 us vs 240.3 us Triton; 2-D/3-D transposes: 98.3–330.4 us vs 77.2–141.4 us Triton).

Two standing architecture constraints shape this design:
1. **Take the mechanism, not the result & CubeK/CubeCL first:**
   - For scheduling decisions, reuse pinned PyTorch 2.14.1's `SIMDScheduling.get_tiling_and_scores` and `ForeachKernelSchedulerNode` partitioning mechanisms directly rather than inventing parallel heuristics.
   - For 2-D transpose tile scheduling, we audited `sources/cubecl/crates/cubecl-std/src/tensor/contiguous/perpendicular.rs` (`copy_perpendicular`) and `sources/cubek/crates/`. `copy_perpendicular` is a copy-only register transpose requiring shapes divisible by `vector_size` (no arbitrary fused elementwise ops, masks, casts, or ragged tails), so we cannot import it as-is for general Inductor pointwise kernels; however, we adopt its **diagonal tile swizzling** mechanism to prevent power-of-two DRAM partition camping on large square transposes, paired with a general padded shared-memory `32x33` transpose-staging tile that supports arbitrary fused Inductor pointwise ops and ragged shapes.
2. **Preserve existing single-kernel contracts and bit-identical manifest realizations:**
   - Existing schema 3/4 descriptors, the `MAX_BUFFERS = 16` single-kernel limit, and all 336 structural manifest realizations for existing 1-D kernels must remain untouched and bit-identical.

## Goals / Non-Goals

**Goals:**
- Close the 2-D/3-D transpose and `FOREACH` horizontal-fusion gaps to match or beat Inductor+Triton on both RTX 3080 and RTX 3090 with zero accuracy loss.
- Preserve every existing runtime safety contract (bounds, aliasing, `read_write` injectivity/confinement, CUDA graph capture, free-threaded GIL=off operation, warm dispatch safety) on both new execution paths.
- Keep `native_matrix` (244/244) and existing 1-D manifest realizations bit-identical.

**Non-Goals:**
- 2-D reduction tiling (`config.triton.tile_reductions`), 3-D pointwise tiling (`z, y, x`), or reduction subkernels inside combo kernels (carved out to standalone CubeCL reduction kernels).
- Changing `MAX_BUFFERS = 16` for non-combo schema 3/4 descriptors.
- Advertising `BackendFeature.PREFER_STORE_LOOP_ORDER` (Halide-only in pinned PyTorch 2.14.1; not advertised by `TritonScheduling`).

## Decisions

### Decision 1: Explicit 2-D `(y, x)` Pointwise Tiling + Padded Shared-Memory Staging (`tiled_2d_pointwise`)

**Mechanism:**
- **Inductor scheduling (`codegen.py`):** In `CubeCLScheduling.get_tiling_and_scores`, for pure pointwise schedules (no reductions, scans, sorts, or templates), delegate to `SIMDScheduling.get_tiling_and_scores` with `max_tiles = 2`. Only accept a 2-D tiling `{"y": Y, "x": X}` when both `Y` and `X` are positive symbolic/constant extents (`Y > 1` and `X > 1`) and the schedule is a plain pointwise kernel; otherwise collapse to `{"x": numel}` exactly as before so existing 1-D kernels are 100% unchanged.
- **Descriptor representation (backward-compatible schema 4 extension):**
  - Keep `schema: 4` and `numel = Y * X` unchanged for all 1-D descriptors.
  - When a pointwise kernel has a 2-D tiling, add optional `"tile_2d": {"y": <index_expr>, "x": <index_expr>}` on the semantic descriptor and encode `y` / `x` index coordinates as `{"op": "tile_y"}` and `{"op": "tile_x"}` (while `linear` remains `tile_y * x_extent + tile_x` if any op references flat linear).
  - *Alternative considered:* Encoding 2-D tiling as 1-D `linear // X` and `linear % X` and pattern-matching it back in Rust. Rejected because explicit `(tile_y, tile_x)` avoids fragile algebraic recovery, works uniformly for dynamic `X`, and matches Inductor's actual range trees (`y`, `x`).
- **Native physical plan (`tiled_2d_pointwise`, `native/src/pointwise/tiled2d.rs`):**
  - **Workgroup & tile geometry:** `[32, 8, 1]` (256 threads) covering a `32x32` `(Y, X)` tile (`4` rows per thread along `y`).
  - **1-D grid launch compatibility:** Launch `grid = tiles_y * tiles_x` as a 1-D grid (`CubePosX`), decoding `(tile_y, tile_x)` in-kernel with optional **diagonal tile swizzling** (from CubeCL `perpendicular.rs`) when `tiles_x >= 4 && tiles_y >= 4` so power-of-two strides do not camp on the same DRAM channels. Using a 1-D `CubePosX` grid preserves the `cuda_ptx_launch` and `fast_dispatch` ABI unchanged and avoids CUDA's 65535 `grid.y` cap.
  - **Exact semantic staging for `y`-unit-stride loads:**
    - Identify top-level pure `load` ops whose index expression has `stride(tile_y) == 1` and `stride(tile_x) != 1` (proven statically over the AST: direct `tile_y`, `tile_y + c * tile_x`, or batched `(tile_y % M) + ...` where `M % 32 == 0` or general fallback still exact!).
    - Allocate one padded shared array `[32 * 33]` of the load's storage dtype per staged load (total shared bytes capped at `<= 48 KiB`; 16-bit loads use 2.1 KiB, fp32 4.2 KiB, fp64 8.4 KiB; `bool`/`fp8` stored via `u8` with bitcast/cast just like `reduction/emit`).
    - **Phase 1 (staging):** `tx = UnitPosX (0..31)`, `ty = UnitPosY (0..7)`. For `k in 0..4`: `ly = tile_y_base + tx`, `lx = tile_x_base + ty + k * 8`. If `ly < Y && lx < X`, load at the **exact semantic index expression** evaluated at `(ly, lx)` and store to `smem[tx * 33 + (ty + k * 8)]`.
    - `__syncthreads()`.
    - **Phase 2 (compute + store):** For `k in 0..4`: `ey = tile_y_base + ty + k * 8`, `ex = tile_x_base + tx`. If `ey < Y && ex < X`, read staged loads from `smem[(ty + k * 8) * 33 + tx]` (bank-conflict-free stride 33), load non-staged (`x`-coalesced / broadcast) inputs directly at `(ey, ex)`, replay all semantic ops identically, and store outputs coalesced along `ex`.
    - Because the exact semantic index expression is evaluated for every element, ragged tails, 3-D/4-D batched transposes (`y0 = y % W, y1 = y // W`), broadcasts, casts, and fused pointwise ops are **100% exact** with zero layout approximations.
    - **Read-write safety:** Exclude any `read_write` buffer from shared-memory transpose staging (and rely on the existing injectivity/confinement checks); if a 2-D kernel has no stageable `y`-unit-stride loads (or exceeds the shared-memory budget, or uses effects/indirect/RNG), keep `scalar_pointwise_baseline` / `vector_pointwise` (mapping `tile_y = linear // X, tile_x = linear % X`).
  - **Deterministic zero-tuning selection (`tuning.py` / `legality.py`):**
    - When a schema-4 descriptor has `tile_2d` and at least one stageable `y`-unit-stride load (and fits shared memory, pure loads, no `read_write` transpose conflict), deterministically select `tiled_2d_pointwise` `[32, 8, 1]` (zero autotuning overhead, 1 compile).
    - Also allow tuning/comparison against `tiled_2d_pointwise` `[32, 8, 1]` with `vec2` or `64x32` on 16-bit if needed to match/beat Triton on `bf16 4096x4096` (measured during Checkpoint 1).

### Decision 2: Schema-6 Horizontal Combo-Pointwise Kernel (`FOREACH` & `combo_kernels`)

**Mechanism:**
- **Inductor scheduling (`codegen.py`, `backend.py`):**
  - Add `BackendFeature.FOREACH` to `CubeCLScheduling.get_backend_features`.
  - Allow `options={"combo_kernels": True}` (bool) in `_resolve_mode_options` (`backend.py`), keeping default `combo_kernels=False` (matching Inductor's default where `FOREACH` handles `torch._foreach_*` and `cat`, while `combo_kernels=True` enables arbitrary independent horizontal fusion).
  - Implement `CubeCLScheduling.codegen_combo_kernel(combo_kernel_node)`:
    1. Extract `subkernel_nodes = combo_kernel_node.get_subkernel_nodes()`.
    2. Inspect each subkernel node: a subkernel is **combo-eligible** if it is a pure or `read_write` 1-D pointwise node (no reductions, scans, sorts, templates, indirect indexing, RNG, atomics, or 2-D tiling), fits within the single-subkernel descriptor rules, and has no cross-subkernel buffer dependency.
    3. **Carve-out:** Any ineligible subkernel node is emitted via standard `self.codegen_node(subnode)` (standalone CubeCL kernel — zero fallback!).
    4. **Partitioning:** Partition eligible subkernels into groups of size `>= 2` such that each group has:
       - `total_unique_buffers <= MAX_COMBO_BUFFERS` (`128`),
       - `total_scalars <= MAX_COMBO_SCALARS` (`128`),
       - `subkernels <= MAX_COMBO_SUBKERNELS` (`64`).
       Any singleton group (`len == 1`) is emitted as a normal standalone CubeCL kernel.
    5. For each combo group, build a **schema-6 combo descriptor** combining the `K` subkernel semantic descriptions (each referencing slices of the shared flat `buffers` and `scalars` tables, with its own `numel` expression and `ops` list) and emit a single `ComboKernelWrapper` call in the Inductor wrapper code.

- **Native compiler & ABI (`schema: 6`, `native/src/pointwise/combo.rs`, `launcher.c`, `lib.rs`):**
  - **Extended combo limits without relaxing single-kernel limits:**
    - Keep `MAX_BUFFERS = 16` in `descriptor.py`, `semantic/mod.rs`, and `lib.rs` for schema 3/4 descriptors (all existing contract tests asserting 17 buffers refused remain intact).
    - Add explicit `MAX_COMBO_BUFFERS = 128` and `MAX_COMBO_SCALARS = 128` for schema-6 combo kernels:
      - `cubecl_torch_metadata` accepts a separate `cubecl_torch_combo_metadata` C ABI (or explicit max-buffer validation for combo handles) supporting up to `128` buffer lengths and `128` scalars (`InfoBuilder` writes into one device metadata buffer, chunked cleanly by `CUDA_PTX_WORD_CHUNK = 256` during capture).
      - `launcher.c` adds `CUDA_PTX_MAX_COMBO_POINTERS = 129` (128 buffers + 1 metadata pointer = 1032 bytes of kernel params, well under CUDA's 4096-byte parameter limit) via `cuda_ptx_launch_combo` (or parameterized pointer limit) while preserving `cuda_ptx_launch`'s strict `<= 17` check for standard kernels.
  - **Sequential block-range dispatch (matching Triton's `SequentialComboKernelGrid`):**
    - Physical plan `combo_pointwise` with workgroup `[256, 1, 1]` and per-subkernel `vector_width` (`1`, `2`, `4`, or `8` for 16-byte aligned contiguous subkernels — deterministic per subkernel based on its dtypes and pointer alignment classes, or uniform `width` per subkernel so each subkernel gets full 16B vector bandwidth!).
    - Each subkernel `i` has `blocks_i = ceil(numel_i / (256 * width_i))`, passed as precomputed exclusive prefix sums `end_0, end_1, ..., end_{K-1}` in the combo kernel's metadata scalars (`scalars[0..K]`)!
    - Launch 1-D grid `grid = end_{K-1}` (0 if all subkernels are empty -> safe no-op!).
    - Inside the kernel: `pid = CubePosX`. Binary search or sequential `if pid < end_0 { ... } else if pid < end_1 { ... } ...` selects subkernel `i`, computes `local_pid = pid - start_i`, and executes subkernel `i`'s vectorized (`width_i`) or scalar (`1`) pointwise body!
    - *Homogeneous body deduplication note:* Even with `K <= 32` distinct branches, each branch is ~10–20 PTX ops (`~300–600` total PTX ops, compiling in milliseconds via NVRTC). For identical subkernel bodies (same op graph, dtypes, and `width`, as in AdamW across 32 layers!), we can evaluate whether per-branch emission already matches Triton's compile & run speed or whether sharing one body with branch-selected pointer loads (like Triton's `foreach_arg*`) helps register count and compile time — verified empirically in Checkpoint 2.

- **Runtime validation, aliasing & warm dispatch (`runtime/launch.py`, `compiler/binding.py`):**
  - **Unified aliasing across ALL subkernels in a combo launch:**
    - Every writable buffer (`"write"` or `"read_write"`) across all `K` subkernels is checked against every other buffer `j != i` in the entire combo launch using the existing unified byte-interval / periodic-disjointness aliasing validator!
    - If subkernel `a` writes `X` and subkernel `b` reads or writes overlapping bytes of `X` (e.g. a user passes aliased inputs `[t, t]` to `torch._foreach_add_`), validation refuses the launch before GPU submission.
    - If subkernel `a` and subkernel `b` write provably disjoint slices of one storage (e.g. `torch.cat` output views), the existing byte-interval disjointness check admits it cleanly!
    - Every `read_write` buffer additionally passes the existing per-subkernel strided-layout injectivity, coordinate injectivity, and address confinement proofs.
  - **CUDA graph capture & free-threaded safety:**
    - Combo launches reuse `LoadedKernel`'s exact metadata upload + capture-pool `cuda_ptx_write_words` path (chunking `> 256` words automatically via `CUDA_PTX_WORD_CHUNK`), so CUDA graph capture/replay and free-threaded concurrency work out of the box.
  - **Warm dispatch:**
    - Standard `LoadedKernel` / `AutotunedKernel` Python warm-dispatch caching handles combo kernels immediately with zero-tuning deterministic plan selection; native `fast_dispatch` (`MAX_BUFS = 17`) safely delegates `> 16`-buffer combo kernels pre-submission to the Python path (and we measure warm host dispatch overhead on `foreach-32` against Triton to confirm whether extending `fast_dispatch` for combo kernels is even needed — 1 combo launch replaces 32 launches, dropping total host dispatch by ~15–30x already!).

### Decision 3: `PREFER_STORE_LOOP_ORDER` Disposition

- Verified directly in pinned PyTorch 2.14.1:
  - Only `.venv/python-deps/torch/_inductor/codegen/halide.py:1860` advertises `BackendFeature.PREFER_STORE_LOOP_ORDER`.
  - `TritonScheduling` (`triton.py:8076-8087`) intentionally omits it so `ir.py:5825` includes both read and write expressions during loop reordering.
- Therefore, `CubeCLScheduling` does not advertise `PREFER_STORE_LOOP_ORDER` and `coverage_inventory.py` marks it `n/a` with this documented reason.

## Risks / Trade-offs

- **[Risk] 2-D tiling activates on non-transpose kernels where 1-D vectorization was faster** → Mitigation: Gate `tiled_2d_pointwise` strictly on proven `y`-unit-stride loads (`stride(tile_y) == 1 && stride(tile_x) != 1`); when no `y`-unit-stride load exists, collapse or select standard 1-D `vector_pointwise` (`width = 16 / elem_size`). Benchmark both `T2d`/`T3d` transposes AND `add_T` AND full scoreboard regressions against Triton.
- **[Risk] 16-bit (`bf16`/`fp16`) `32x32` scalar shared-memory transpose leaves bandwidth on the table vs Triton on `4096x4096`** → Mitigation: Measure `32x32` scalar vs `64x32` / `vec2`-staged 16-bit tiles empirically on RTX 3080 and RTX 3090 against Triton (`114.7 us` on `4096x4096 bf16`) and take whichever matches/beats Triton.
- **[Risk] Large combo kernels (32+ subkernels) increase NVRTC compile time or register pressure** → Mitigation: Keep `MAX_COMBO_BUFFERS = 128` / `MAX_COMBO_SUBKERNELS = 32` (configurable/tuned so partitioning stays fast, matching Triton's 2-kernel partition on 32-tensor AdamW), and test homogeneous body sharing if compile time or register pressure shows up in benchmarks.
- **[Risk] Cross-subkernel `read_write` aliasing or zero-element subkernels in `FOREACH`** → Mitigation: Unified all-pairs buffer aliasing check across the whole combo launch + explicit handling of `numel_i == 0` (`blocks_i == 0`, skipped cleanly in prefix sums and grid).
- **[Risk] Regressing existing 1-D manifest or `native_matrix` realizations** → Mitigation: Keep 1-D descriptors and emitters untouched; run `native_matrix` (244/244) and `manifest_check` on existing corpus cases to verify zero unintended IR/CUDA/PTX diffs.
