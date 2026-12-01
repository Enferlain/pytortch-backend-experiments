# Tasks

## 1. Ecosystem Composed-Reduction Primitives (`sources/cubek`)

- [ ] 1.1 Generalize `HeldRow` slot storage and balanced cooperative row-ownership helpers (`Unit`, `CubeGroups`, `Plane`, `Cube` using `cubek-reduce`'s `Accumulable::across_row` and balanced plane-shuffle trees rather than sequential loops) in `sources/cubek/crates/cubek-microkernel/src/compose/`, verifying `cargo test -p cubek-microkernel` and `cargo test -p cubek-rms-norm` both compile and pass without breaking existing RMSNorm microkernels.
- [ ] 1.2 Implement `ComposeRoutineProblem`, stage-hook traits (`ComposeStage0`, `ComposeOuterStage`, `ComposeStage1`), and both `HeldRow` (register-held with explicit register/line-budget decline in `prepare`) and `Streaming` (re-read) routine families in `sources/cubek/crates/cubek-reduce/src/compose/`, verifying numerical exactness, uneven-extent bounds safety (`D ∈ {37, 64, 773, 1024, 4096, 8192}`), and zero local-memory spills in `HeldRow` via `cargo test -p cubek-reduce compose`.
- [ ] 1.3 Implement opaque `ComposeCandidate::list(hw)`, `try_prepare_problem`, `prepared_group` deduplication, `KernelEstimate`, and zero-tuning `ComposeCandidate::select_by_rule(hw, problem)` (selecting across ownership topologies and `HeldRow` vs `Streaming` transitions), verifying selection transitions with `cargo test -p cubek-reduce compose` and recording CubeK changes in `sources/NOTES.md`.

## 2. Native Bridge Stage-DAG Lowering & Multi-Stage Replay (`cubecl_torch/native/bridge`)

- [ ] 2.1 Implement domain-typed stage-DAG analysis (`Outer` vs `Element` domain inference, barrier layering, `ElementLive`/`OuterLive` cuts, and widened-cast narrowing for physical retention) over schema-3 descriptors in `cubecl_torch/native/bridge/src/composed.rs`, verified by Rust unit tests covering captured `rmsnorm_fwd`, `rmsnorm_dx`, `row_center`, `l2_norm` descriptors and Milestone-1 rejection of `softmax`/`layernorm` (`cargo test --manifest-path cubecl_torch/native/bridge/Cargo.toml`).
- [ ] 2.2 Add seeded SSA emission (`emit_with_seeds`) to `cubecl_stage0::replay` and reuse `fusion.rs`'s aliased `SequenceArg<RecordedBuffer>` and `CoordMapping` (`decode_line_lanes`) to implement `ComposeStage0`, leader-guarded `ComposeOuterStage` (executing `"outer"` stores and broadcasting `OuterLive`), and `ComposeStage1` (both `HeldRow` and `Streaming` modes), verified by Rust bridge tests (`cargo test --manifest-path cubecl_torch/native/bridge/Cargo.toml`).
- [ ] 2.3 Expose generic C FFI endpoints `bridge_composed_reduce_candidates` and `bridge_composed_reduce_launch` in `cubecl_torch/native/bridge/src/lib.rs` (preserving `ContextGuard`, `CallerAllocator`, `with_fp_compilation`, `with_static_sizes`, opaque pinning, and `CUBEK_RULE` resolution), build with `cubecl_torch/native/build.sh`, and verify symbol exports and a Python smoke launch on CUDA.

## 3. Python Bridge, Semantic Admission & Generic Integration (`cubecl_torch`)

- [ ] 3.1 Extend `cubecl_torch/inductor/operand_layout.py` with `composed_operand_layout` checking layout agreement across all full-domain loads and reduction-scope stores while permitting outer-broadcast and reduction-broadcast loads, verified by targeted pytest unit tests covering agreeing, broadcast, and disagreeing layouts.
- [ ] 3.2 Wire `composed_reduce_candidates` and `composed_reduce_launch` into `cubecl_torch/runtime/bridge.py`, add Milestone-1 semantic admission (`composed_operand` / `composed_reduce_reason`) and opaque `COMPOSED_REDUCE` candidate evaluation (deduplication, pinning, `CUBEK_RULE` dynamic-shape handling, named rejections) in `cubecl_torch/inductor/legality.py` and dispatch glue, verified by unit tests confirming generic admission on RMSNorm and non-normalization graphs, named rejections on out-of-scope graphs, and `fused_reduce` continuing to refuse reduction-scope stores.
- [ ] 3.3 Add exactness, bounds, and `runtime-bridge` contract tests in `cubecl_torch/testing/` verifying exact float64 matches on small-integer inputs (shared intermediates, mixed-precision casts, outer/reduction broadcasts, dual-scope stores, uneven row extents), Compute Sanitizer `memcheck` cleanliness, CUDA graph capture/replay, and free-threaded multi-stream concurrent launches (`stage0/.venv/bin/python -m pytest -n 4`).

## 4. Dual-GPU Qualification & Integration Verification

- [ ] 4.1 Run paired Inductor+Triton numerical-band qualification across distinct prepared physical configurations (`HeldRow` and `Streaming`, deduplicated only by `prepared_group`) on RMSNorm forward (`f32`/`bf16`/`fp16`), RMSNorm backward `dx` (`f32`/`bf16`/`fp16`), varied non-normalization workloads (row-centering, L2 normalization, gated row scaling, multi-output composed reductions), and dynamic-shape transitions on RTX 3080 and RTX 3090, distinguishing non-applicability, compilation failure, numerical failure, performance deficit, and missing measurements in `cubecl_torch/testing/results/composed-reduction-bridge.md`.
- [ ] 4.2 Measure fixed-clock `ncu` kernel-only time, CUPTI complete-device execution, warm host time, and cold first-call cost against Inductor+Triton on RTX 3080 and confirm on RTX 3090 across the qualification workloads; fix demonstrated CubeK deficiencies in `sources/cubek` or record unresolved gaps with root causes on beads without backend admission workarounds.
- [ ] 4.3 Gate qualified composed-reduction configurations in `cubek_qualification_reason`, update `docs/architecture.md`, run the full quality gate (`stage0/.venv/bin/python -m pytest -n 4`, `ruff format --check`, `ruff check`, `cargo fmt --check`, `cargo clippy -- -D warnings`), clean up temporary caches/profiles, and complete a fresh diff review.

## Workflow follow-up

- Sync delta specs (`openspec sync-specs`) and archive `composed-reduction-bridge` after implementation, qualification, and review are complete.
- Push updated `sources/cubek` subtree commits to the fork when approved.
