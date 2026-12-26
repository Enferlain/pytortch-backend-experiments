# Scoreboard Qualification: `dynamic-symbolic-indexing` (`4z8.18`, `4z8.22`)

Measured on **NVIDIA GeForce RTX 3080 (`cuda:1`)** under isolated CPython 3.14t (`GIL=off`, `triton` absent), compared against the prior `graceful-gil-free-fallback` Checkpoint 2 baseline ([`cp2-graceful-fallback-2026-12-25/summary.md`](graceful-gil-free-fallback/cp2-graceful-fallback-2026-12-25/summary.md)).

Preserved machine-readable artifacts: [`dynamic-symbolic-indexing/`](dynamic-symbolic-indexing/) (`anima-cubecl.json`, `anima-cubecl-strict.json`, `kohaku_moss_ops-cubecl.json`, `sdxl-cubecl.json`, `summary.md`).

## Summary of Capability Impact

Implementing n-ary signed-`int64` `max`/`min` index/layout rules (`4z8.18`), launch-invariant positive-divisor proving and host-scalar lifting (`4z8.22`), and exact `safe_gcd` cancellation in `CubeCLKernel._split_iteration_ranges` for 1D flat tiling over repeated dynamic symbols (`((2048*s**2)//s)`) eliminated **100% of `4z8.18` and `4z8.22` rejections** and **100% of `inner_graph_fallback` events** across all three affected real workloads:

| Workload | Metric | Before (CP2) | After (`dynamic-symbolic-indexing`) |
| --- | --- | --- | --- |
| **`anima`** | Status / GIL | `ok` / `off` | **`ok` / `off` (also `ok` under `--on-reject fail` strict!)** |
| | `inner_graph_fallback` | `1` | **`0`** |
| | `node_fallback` | `13` | **`0`** |
| | `4z8.18` / `4z8.22` rejections | `14` (`4z8.18`) | **`0`** |
| | CubeCL kernel calls (GPU ms) | `308` (`8.9 ms`) | **`1568` (`68.2 ms`)** |
| | `fallback` NVTX bucket GPU ms | `617.5 ms` (`7252` calls) | **`0.0 ms` (`0` calls)** |
| | `aten_other` GPU ms | `21.9 ms` | `8.1 ms` |
| | Step GPU-elapsed ms (median) | `925.5 ms` | `689.4 ms` |
| | Output / Grad-norm rel err | `0.0124` / `0.0019` | `0.0125` / `0.00281` (`0` nonfinite) |
| **`kohaku_moss_ops`** | Status / GIL | `ok` / `off` | `ok` / `off` |
| | `inner_graph_fallback` | `4` | **`0`** |
| | `node_fallback` | `53` | **`3`** (only `4z8.25` indirect gather-reduce) |
| | `4z8.18` / `4z8.22` rejections | `54` (`21` `4z8.18` + `33` `4z8.22`) | **`0`** |
| | CubeCL kernel calls (GPU ms) | `27` (`7.3 ms`) | **`56` (`21.1 ms`)** |
| | `fallback` NVTX bucket GPU ms | `134.6 ms` (`196` calls) | **`0.0 ms` (`0` calls)** |
| | `aten_other` GPU ms | `15.7 ms` | `1.1 ms` |
| | Step GPU-elapsed ms (median) | `191.8 ms` | `98.6 ms` |
| | Output rel err | `2.29e-05` | `0.0025` |
| **`sdxl`** | Status / GIL | `ok` / `off` | `ok` / `off` |
| | `inner_graph_fallback` | `3` | **`0`** |
| | `node_fallback` | `106` | **`49`** (only `4z8.7` multi-dim reduction) |
| | `4z8.18` / `4z8.22` rejections | `36` (`19` `4z8.18` + `17` `4z8.22`) | **`0`** |
| | CubeCL kernel calls (GPU ms) | `2064` (`151.1 ms`) | **`2121` (`155.6 ms`)** |
| | `fallback` NVTX bucket GPU ms | `6.3 ms` (`109` calls) | **`0.0 ms` (`0` calls)** |
| | `aten_other` GPU ms | `8.0 ms` | `2.2 ms` |
| | Step GPU-elapsed ms (median) | `670.4 ms` | `685.7 ms` |
| | Output / Grad-norm rel err | `0.00848` / `0.0134` | `0.00896` / `0.00955` |

## Attribution & Measurement Notes

- **Fallback bucket vs. `node_fallback` vs. step time:** The `fallback` kernel class measures GPU kernels launched inside `EagerFallbackOutputCode` NVTX scopes (`inner_graph_fallback` and `region_fallback`). Node-level ATen fallbacks (`node_fallback`, emitted as Inductor `FallbackKernel` externs inside compiled wrappers) run directly in the compiled graph and are counted under `aten_other` (`1.1 ms` total in `kohaku_moss_ops`, `2.2 ms` total in `sdxl`), not `fallback`. Total step times are measured with unfixed GPU clocks (`nvidia-smi` readings recorded in each JSON) and include vendor-library/attention execution, so step-time deltas should not be equated one-to-one with fallback-bucket reduction.
- **Strict verification (`anima-cubecl-strict.json`):** `anima` also passes `--on-reject fail` (`status: ok`, `GIL: off`, `cubecl: 1`, `first_step_s: 84.2 s`, `peak_memory_gib: 17.23 GiB`, `output_rel_l2_max: 0.0125`, `grad_norm_rel_max: 0.00259`, `nonfinite_grads: 0`).
- **Revision provenance:** The preserved JSONs record `environment.revisions.experiments = 04a1b4918` because they were captured against the uncommitted `dynamic-symbolic-indexing` working tree prior to commit `2e9df14b8` (only the four post-review edge-case fixes and tests were added before committing `2e9df14b8`, verified by full `pytest` and `manifest_check`). `scoreboard/run_one.py` now records `environment.worktree.experiments` (clean/dirty state plus worktree diff SHA-256) on all future runs.
- **Remaining non-`4z8.18`/`4z8.22` walls on these workloads:**
  - `anima`: **none** (100% native CubeCL).
  - `kohaku_moss_ops`: `3` `node_fallback` ops from `4z8.25` (indirect reduction / lazy subblock scheduling).
  - `sdxl`: `49` `node_fallback` ops across `16` regions from `4z8.7` (multi-dimensional reduction).
