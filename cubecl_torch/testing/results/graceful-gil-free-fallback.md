# Graceful GIL-Free Fallback Qualification (`graceful-gil-free-fallback`, bead `4z8.3`)

**Date:** 2026-12-25
**Runtime:** CPython 3.14.5 free-threaded (`sys._is_gil_enabled() is False`, `triton` absent), PyTorch 2.14.1+cu130, native release build (`sources/cubecl @ 77de845e0`, `sources/cubek @ c11c732d5`).
**Scoreboard runs:**
- **Strict baseline (`--on-reject record`):** [`scoreboard/results/pre-fallback-census-2026-12-25/summary.md`](../../../scoreboard/results/pre-fallback-census-2026-12-25/summary.md) (RTX 3090 `cuda:0`, `tuning="first_use"`), plus baseline compilation probes on RTX 3080 (`cuda:1`).
- **Checkpoint 1 (`--on-reject fallback`, Option B):** independent AOT `inner_graph_fallback` + `region_fallback` + `cpu_policy="auto"` (after fixing standalone bead `8q7` and `compiler/indexing.py` divisor positivity alignment).
- **Checkpoint 2 (`--on-reject fallback`, Option C):** [`scoreboard/results/cp2-graceful-fallback-2026-12-25/summary.md`](../../../scoreboard/results/cp2-graceful-fallback-2026-12-25/summary.md) (RTX 3080 `cuda:1`, `tuning="first_use"`, `--warmup 1 --steps 3`), plus baseline compilation/step probes for `wan22` and `cosyvoice3`.

## Architecture Verified

1. **Layered policy & eligibility (`cubecl_torch/inductor/fallback.py`, `backend.py`, `admission.py`):**
   - `fallback="strict"` (default) and `cpu_policy="strict"` (default under strict) remain 100% behavior-preserving for qualification, corpus manifests (`336/336`, `0` diffs), and `rejections="all"` inventory.
   - `cpu_policy` (`"strict" | "auto" | "aten" | "cpp"`) is decoupled from `fallback`; `"auto"` probes usable C++ CPU codegen in an isolated subprocess (parent-owned temp dir, `PYTHON_GIL=0` forwarded, zero parent env/GIL contamination) and selects `"aten"` (`disable_cpp_codegen=True`) when C++ codegen is unusable.
   - **Gate A** (`classify_recoverable_exception`) admits only recognized `UnsupportedCubeCL` and `TritonMissing` capability refusals; explicit policy violations (`UnsupportedPolicyContract`: `align_random_eager`, `numerics=="strict"`, invalid `rng_policy`), invalid configs, `RestartAnalysis`, `CubeCLBackendUnavailable`, `MalformedDescriptor`, `LaunchContractError`, and general errors always propagate.
   - **Gate B** (`verify_eager_replacement`) conservatively verifies device-applicable PyTorch dispatch keys (with CUDA > CPU dispatch priority), multi-overload `OpOverloadPacket`s, receiver-checked `call_method`s, verified Triton-free HOPs, and recursively nested `GraphModule`s before accepting any fallback path.
   - **Live state & zero execution-time retry:** `snapshot_graph_module` copies only the FX graph while preserving exact live parameter/buffer/module identities (verified on both outer region and inner AOT compilation). Proactive saved-tensor layout constraints (`GRACEFUL_LAYOUT_PATCHES`) keep forward saved activations layout-compatible across lazy backward fallback without runtime copies.
2. **Checkpoint 2 node-level recovery (`cubecl_torch/inductor/node_fallback.py`):**
   - **Pass 1 (targeted pre-lowering):** per-compile `decompositions` copy preserves reflect-pad (`4z8.26`) and unsupported RNG (`4x9.5`) ATen ops without mutating global registries; thread-local `ContextVar`-gated `GraphLowering.call_function` hook routes marked FX nodes (`4z8.7` non-adjacent multi-dim reductions, `4z8.26`, `4x9.4` special ops, `4x9.5`, `4x9.12` unsupported atomic/scatter modes) via `fallback_handler(target, add_to_fallback_set=False)`. When `cpu_policy` resolves to `"aten"`, non-placeholder CPU scalar ancestors of forced fallback nodes are routed to ATen CPU `FallbackKernel` (`cpu_execution`) so realizing inputs never triggers `CppScheduling`.
   - **Pass 2 (isolated, bounded origin-guided re-lowering, `max_retries = 2`):** scans all rejected `SchedulerNode`s in one `pre_fusion` pass, rolls back `ShapeEnv` guards/constraints on every failed attempt, selects minimal verified fallbackable FX origins (handling `4z8.25` indirect-in-reduction, `4z8.18`/`4z8.22` unencodable symbolic layout sub-chains, and semantic-op/reduction/atomic evidence), keeps failed attempts strictly in `recovery_attempts` diagnostics, and degrades cleanly through Gate B when retries are exhausted or origins are non-fallbackable.

## Before vs After Scoreboard Comparison (All 10 Workloads)

All completed runs below finished with **`GIL = off`** (`sys._is_gil_enabled() is False`) and **`triton` unimported**.

| Workload | Strict Baseline (`--on-reject record`, 3090) | Checkpoint 1 (`--on-reject fallback`, 3080) | Checkpoint 2 (`--on-reject fallback`, 3080) | CubeCL Calls (Strict → CP1 → CP2) | Fallback GPU ms (CP1 → CP2) | Output / Grad Rel Err (CP2) |
|---|---|---|---|---|---|---|
| `krea2` | `ok`, `cubecl 7/7` | `ok`, `cubecl 7/7` | `ok`, `cubecl 7/7` (`0` fallbacks) | `76` → `76` → `76` (`50.5 ms`) | `0.0` → `0.0` | `0.00369` / `0.00303` |
| `moss_image` | `ok`, `cubecl 1/1` | `ok`, `cubecl 1/1` | `ok`, `cubecl 1/1` (`0` fallbacks) | `58` → `58` → `58` (`10.7 ms`) | `0.0` → `0.0` | `0.00438` / `0.00102` |
| `qwen_image21` | `ok`, `cubecl 1/1` | `ok`, `cubecl 1/1` | `ok`, `cubecl 1/1` (`0` fallbacks) | `72` → `72` → `72` (`14.6 ms`) | `0.0` → `0.0` | `0.00154` / `0.00109` |
| `optimizer` | `ok`, `cubecl 3, rej 2` | `ok`, `cubecl 3, region_fb 1` | `ok`, `cubecl 3, region_fb 1` (`0` node/inner fb) | `107` → `107` → `107` (`4.4 ms`) | `0.1` → `0.1` | `3.05e-06` / – |
| `minimax_h3` | `ok`, `cubecl 2, rej 2` | `ok`, `cubecl 2, region_fb 2` | `ok`, `cubecl 2, region_fb 2` (`0` node/inner fb) | `40` → `38` → `39` (`6.9 ms`) | `66.4` → `65.9` | `0.000749` / `0.00118` |
| `kohaku_moss_ops` | `ok`, `cubecl 4, rej 7` | `ok`, `cubecl 4, inner_fb 7` (`10` inner) | `ok`, `cubecl 4, node_fb 3, inner_fb 4` (`53` node, `4` inner, `1` cpu) | `15` → `15` (`2.8 ms`) → **`27` (`7.3 ms`)** | `186.5` → **`134.6`** (-28%) | `2.29e-05` / – |
| `anima` | `ok`, `cubecl 0, rej 1` | `ok`, `inner_fb 1` (`2` inner) | `ok`, `13` node_fb + `1` inner_fb (entire fwd on CubeCL) | `0` → `0` → **`308` (`8.9 ms`)** | `919.9` → **`617.5`** (-33%) | `0.0124` / `0.0019` |
| `sdxl` | `failed` (`8q7` on `R10`; `1/18` compiled) | `ok` (post-`8q7`), `cubecl 2, inner_fb 16` (`19` inner) | `ok`, **`node_fb 15, inner_fb 3`** (`106` node, `3` inner) | `0` (failed) → `1,898` (`146.4 ms`) → **`2,064` (`151.1 ms`, 24% GPU)** | `128.9` → **`6.3`** (-95%; host `176.2 → 7.8 ms`) | `0.00848` / `0.0134` |
| `wan22` *(baseline probe)* | `6/8` compiled (3080 probe; `2` CPU rejected; 3090 `first_use` hit `zah.11`) | `8/8` compiled (`6` CUDA + `2` CPU) | **`step=ok`, `8/8` regions compiled** (`42` extern, `5` `cpu_execution`, `0` fallbacks, `GIL=off`, 3080 `baseline` tuning) | `6/8` → `8/8` (`0` CUDA fallbacks) | `0.0` | full step ok |
| `cosyvoice3` *(upstream Inductor bug)* | `ok` (`cubecl 2, rej 9`; rejected regions ran eager) | `failed` (upstream `InductorError: NotImplementedError: NoneLayout` on newly admitted CPU/mixed region) | `baseline` probe: regions `0–15` compile cleanly (`2.2 GiB` RSS); region `16` (`HiFi-GAN _stft`) hits upstream PyTorch 2.14.1 Inductor `AssertionError` (`gen_alias_from_base` ViewMeta `(2, 6241, 9)` vs `(2, 9, 6241)`) once `reflection_pad1d` succeeds — reproduced identically on stock Inductor+Triton (`first_use` on `R11` also hits host memory pressure) | `2/11` → upstream PyTorch bug on `_stft` | – | propagated cleanly per Gate A (never swallowed) |

### Five-Way Provenance Breakdown (Checkpoint 2, RTX 3080)

| Workload | `inductor_extern` | `cpu_execution` | `node_fallback` | `inner_graph_fallback` | `region_fallback` | Recovery Attempts (diagnostics) |
|---|---:|---:|---:|---:|---:|---:|
| `krea2` | 26 | 0 | 0 | 0 | 0 | 0 |
| `moss_image` | 14 | 0 | 0 | 0 | 0 | 0 |
| `qwen_image21` | 37 | 0 | 0 | 0 | 0 | 0 |
| `optimizer` | 57 | 0 | 0 | 0 | 1 | 0 |
| `minimax_h3` | 12 | 0 | 0 | 0 | 2 | 0 |
| `kohaku_moss_ops` | 7 | 1 | 53 | 4 | 0 | 17 |
| `anima` | 18 | 0 | 13 | 1 | 0 | 4 |
| `sdxl` | 489 | 0 | 106 | 3 | 0 | 4 |
| `wan22` *(baseline)* | 42 | 5 | 0 | 0 | 0 | 0 |

### Key Takeaways

1. **Zero regressions on 100%-CubeCL workloads:** `krea2`, `moss_image`, and `qwen_image21` execute with `0` fallbacks across all five categories, matching strict CubeCL kernel counts (`76`, `58`, `72`).
2. **Dramatic SDXL & Anima rescue:**
   - **SDXL:** Resolving standalone bead `8q7` + `compiler/indexing.py` divisor alignment + Pass 1/Pass 2 node fallback took SDXL from failing at `1/18` regions to running end-to-end with `2,064` CubeCL launches (`151.1 ms`, 24% of total GPU time), slashing fallback GPU time by **95%** (`128.9 → 6.3 ms`) and fallback host overhead by **96%** (`176.2 → 7.8 ms`), reducing step time from `724.0 → 670.4 ms`.
   - **Anima:** Went from `0` CubeCL kernels in strict and Checkpoint 1 to `308` CubeCL kernels (`8.9 ms`) in Checkpoint 2 by recovering the forward graph with `13` targeted `node_fallback` nodes (`fallback` GPU time `-33%`, `919.9 → 617.5 ms`).
   - **Wan 2.2:** Independent `cpu_policy="auto"` compiles and executes all `8/8` regions (`5` `cpu_execution` events, `0` fallbacks, `GIL=off`) in a single baseline step on RTX 3080.
   - **`kohaku_moss_ops`:** Pass 2 rescued all 3 `4z8.25` gather-then-reduce regions (`inner_graph_fallback` `10 → 4`, CubeCL calls `15 → 27`, fallback GPU time `186.5 → 134.6 ms`).
3. **Strict error boundary upheld on `cosyvoice3`:** Once Pass 1 unlocked `reflection_pad1d`, `cosyvoice3` HiFi-GAN `_stft` hit a confirmed upstream PyTorch 2.14.1 Inductor bug (`gen_alias_from_base` ViewMeta shape mismatch on complex `permute` + `view_as_real`, reproduced identically on stock PyTorch 2.14.1 Inductor+Triton). Gate A correctly propagated the `AssertionError` rather than masking an upstream compiler bug.

## Quality Gates Verified

- `ruff format --check .` and `ruff check .`: **PASS** (`0` issues)
- Full test suite (`pytest -n 4`): **864 passed, 16 skipped, 0 failed** (plus post-review-fix targeted re-run: **39/39 passed** across `test_node_fallback.py`, `test_fallback_policy.py`, `test_fallback_aot.py`, `test_graceful_fallback.py`, `test_coverage_inventory.py`, `test_layers.py`)
- Strict corpus manifest (`cubecl_torch.testing.manifest_check check --jobs 6`): **PASS** (`336/336` cases, `0` diffs)
- Native Gemini Helium (High) review: **APPROVED** (all 9 review findings verified fixed)
