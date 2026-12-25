# Proposal

## Why

Today `cubecl_torch.inductor.compile_backend` fails fast on the first unsupported construct (or runs an entire Dynamo region eagerly in scoreboard `record` mode), so a single unsupported op or CPU bookkeeping graph blocks whole-model compilation on CPython 3.14t without the GIL. Our 2026-12-25 strict 10-workload census shows that after the December coverage wave (`krea2`, `moss_image`, and `qwen_image21` now compile 100% cleanly on CubeCL), the remaining rejections across `wan22`, `sdxl`, `cosyvoice3`, `kohaku_moss_ops`, `anima`, `minimax_h3`, and `optimizer` concentrate in a small number of specific boundaries: CPU/mixed-device inputs (`wan22` 2/8, `cosyvoice3` 3/11), backward-only multi-dim reductions (`sdxl` 15/17 rejected regions have clean forward graphs), user-visible mutation (`minimax_h3`, `optimizer`, `cosyvoice3`), and isolated pre-fusion `index`/`4z8.25` nodes inside large blocks (`anima` 17/112 nodes, `cosyvoice3` `R11`/`R13` ~12% of nodes). Adding a layered, GIL-free graceful fallback built directly on PyTorch Inductor's existing boundaries makes the backend usable end-to-end on real workloads while keeping strict qualification intact and surfacing exact per-category coverage.

## What Changes

- **Two-checkpoint layered architecture (Bead `4z8.3`):**
  - **Checkpoint 1 (Option B — Policy, CPU/Mixed-Device, Independent AOT Graph & Region Fallback, Provenance):**
    - Add explicit `fallback` policy (`"strict"` default for qualification/tests, `"graceful"` for end-to-end execution) and an independent `cpu_policy` (`"strict"` / `"auto"` / `"aten"` / `"cpp"`, keeping `"cpu"` device dispatch decoupled from fallback so future `cubecl-cpu` or other runtimes plug in cleanly without rewriting fallback). `cpu_policy="auto"` verifies usable CPU compilation rather than mere executable presence.
    - Lift the pre-AOTAutograd CUDA-only input gate when CPU execution is enabled so CPU-only (`wan22` `R03`/`R04`) and mixed CPU+CUDA (`cosyvoice3` `R06`/`R10`/`R12`) graphs dispatch CPU ops and `DeviceCopy` natively through Inductor while CUDA ops compile through `CubeCLScheduling`.
    - Separate **exception eligibility** (`UnsupportedCubeCL` or `TritonMissing` only; never explicit execution policy violations, invalid configuration, `RestartAnalysis`, `CubeCLBackendUnavailable`, `MalformedDescriptor`, `LaunchContractError`, or arbitrary runtime/compiler errors) from **replacement-path eligibility** (requiring a verified GIL-free, Triton-free eager replacement for the target graph rather than unconditionally wrapping `sub_gm.forward`).
    - Proactively constrain incompatible Inductor layout transformations (`layout_optimization=False`, `force_layout_optimization=False`, `comprehensive_padding=False`, `pad_outputs=False`, `keep_output_stride=True`, `strict_output_strides=True`) in graceful mode so forward saved tensors remain layout-compatible even when backward fallback is discovered lazily, preserving mutation and alias semantics without arbitrary runtime copies.
    - Add independent forward/inference/backward inner-graph fallback at `compile_fx`'s `inner_compile` boundary via `EagerFallbackOutputCode` (with lazy backward policy lifetime and AOT cache bypass) plus Dynamo region fallback for pre-AOTAutograd recognized capability refusals (e.g., user-visible mutation `4z8.9`), with zero execution-time retry.
    - Emit structured 5-way provenance (`inductor_extern`, `cpu_execution`, `node_fallback`, `inner_graph_fallback`, `region_fallback`) separating final accepted compilation and actual execution records from attempted recovery diagnostics, and wire scoreboard reporting/timing attribution so fallbacks never count as CubeCL coverage.
  - **Checkpoint 2 (Option C — Targeted Pre-Lowering & Bounded Node-Level Recovery, refined after Checkpoint 1 evidence):**
    - Informed by Checkpoint 1's end-to-end workload evidence and the refreshed 2026-12-25 strict census, add targeted pre-lowering ATen `FallbackKernel` routing and isolated, bounded origin-guided re-lowering (with isolated compiler-local state, symbolic constraints, and diagnostic-only attempt provenance), degrading to `inner_graph_fallback` only when the inner graph passes replacement-path eligibility.
- **Explicit non-goals:**
  - Do not implement any currently unsupported operators or index expressions (`4z8.7`, `4z8.18`, `4z8.22`, `4z8.25`, `4z8.26`, `4z8.9`, `4x9.4`, `4x9.5`, `4x9.10`, `4x9.12`).
  - Do not build a parallel graph executor or runtime execution retry; reuse Inductor's `FallbackKernel`, CPU device dispatch, `DeviceCopy`, and AOTAutograd `inner_compile` boundaries.
  - Do not fix unrelated runtime bugs discovered during the census (the SDXL `R10` size-1-dim `LaunchContractError` stride guard is tracked separately as bead `8q7`).
  - Do not implement a `cubecl-cpu` runtime backend in this change (only keep CPU execution policy decoupled so it remains cleanly extensible).

## Capabilities

### New Capabilities
- `graceful-fallback`: Layered, GIL-free, Triton-free fallback and CPU execution dispatch for Inductor graphs, covering strict vs graceful policy contracts, recognized-capability exception filtering, independent AOT forward/backward and region fallback, targeted pre-lowering and bounded node-level `FallbackKernel` recovery, semantic/no-retry guarantees, and structured 5-way provenance.

### Modified Capabilities
- `inductor-backend`: Extend `torch.compile backend entry point` and `Observable rejection` requirements to expose explicit `fallback` and `cpu_policy` parameters while preserving strict fail-fast and `rejections="all"` inventory contracts as the qualification baseline.

## Impact

- **Backend & admission (`cubecl_torch/inductor/`):** `backend.py`, `__init__.py`, `admission.py`, `rejections.py`, plus new focused modules for fallback policy/adapter/provenance (`fallback.py`) and Checkpoint 2 node-level recovery (`node_fallback.py`); minimal or zero PyTorch overlay delta (`overlay.py`, checked during design).
- **Scoreboard (`scoreboard/`):** `run_one.py`, `run_all.py`, `report.py` gain `--on-reject fallback` (or graceful fallback mode) and structured 5-way fallback provenance + timing attribution alongside existing `fail` and `record` modes.
- **Tests (`cubecl_torch/testing/`):** New unit and GPU integration suites covering strict vs graceful policies, CPU/mixed-device execution, independent fwd/bwd fallback (including lazy backward and saved-tensor layouts), AOT cache safety, mutation/aliasing/RNG/dynamic-shape preservation, non-fallbackable error propagation, Triton-free `TritonMissing` gating, node-level `FallbackKernel` recovery, and GIL-free verification.
- **Beads & docs:** Addresses `4z8.3` and provides the clean measurement foundation for `4z8.4`; updates `docs/architecture.md`, `cubecl_torch/README.md`, and `cubecl_torch/testing/coverage_inventory.{py,md}` upon completion.
