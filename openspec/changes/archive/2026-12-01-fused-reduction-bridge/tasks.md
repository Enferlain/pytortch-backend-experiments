# Tasks

Each group closes the same way:

1. Run the gates:
   - style: ruff format, ruff check, `cargo fmt` and clippy (`-D warnings`) for `native/` and the
     bridge crate;
   - the full suite (`-n 4`, output to a file);
   - the manifest check.
2. Get a Sonnet (medium) review of the group's diff, then verify and fix its findings.
3. Commit the group.

Also:

- One GPU job at a time. Never rebuild native pieces while one runs.
- Time on the 3080 with a clock warm-up, and confirm on the 3090.
- Delete scratch caches and ncu/nsys reports when done.

The reference graphs are the RMSNorm backward weight gradient:

- 64×1024 (one column reduction);
- 8192×1280 (a split first stage and a column-sum second stage);
- each in float32 and bfloat16.

## 1. Burn's fused reduce end to end (design 9)

- [x] 1.1 Build a small CUDA program on the `.stage0-sources/burn` checkout, with its own CubeCL pin and fusion enabled. It computes `(g·x·rstd[:, None]).sum(0)` at both shapes and dtypes. Confirm from Burn's fusion logging (or the compiled kernel names) that it runs as one fused reduce. Verify: the program prints results matching a float64 reference, and its kernel census shows the fused reduce kernel. Result: exact everywhere, but Burn's planner never selects its fused reduce (a scoring tie and a zero score); with the reduce credited in a scratch probe, float32 runs as one `reduce_kernel_fused` (`results/fused-reduction-bridge.md`).
- [x] 1.2 Time Burn's fused kernel and Inductor+Triton's kernels for the same computation under ncu at fixed clocks on the 3080, and record Burn's selected routine. Verify: the table is in `cubecl_torch/testing/results/fused-reduction-bridge.md`, with the Burn and CubeCL revisions used.

## 2. Layout and coverage on the Python side (design 5)

- [x] 2.1 At codegen, record the virtual layout (output dimensions plus the reduction dimension, with strides) of each load feeding the reduction operand, from Inductor's `BlockPatternMatcher`. Record nothing when it doesn't match. Full-size loads must agree, and the agreed layout is recorded; no reference is chosen (design 5). Verify: unit tests on the captured semantics (64×1024 and 8192×1280, both dtypes). The split stage, with S splits as Inductor chooses them for the GPU, gets outer [S, 1280] with strides [8192/S·1280, 1] and reduction [8192/S] with stride 1280; `rstd[r]` is a broadcast and doesn't compete; an index no block pattern matches (a `roll`) gets no layout (a gather is refused before fusion); two full-size loads with different strides get no layout.
- [x] 2.2 Add the fused bridged kind's coverage reason in `legality.py`. It admits one `sum` reduction, loads and per-element ops before it, per-output ops and stores after it, and an agreed layout. Loads inside masked regions (`body` ops) are not covered and refuse, so a masked full-size load is never mixed with unmasked ones. Each refusal names the part not covered: a reduction-scope store, several reductions, a non-sum reduction, no layout, or full-size loads that disagree (naming both layouts). Verify: tests for each refusal, including RMSNorm forward's reduction-scope store (spec "Per-element pass over the row") and spec "Loads that disagree on layout".
- [x] 2.3 Narrow the "Fused body" scenario in `openspec/changes/torch-runtime-bridge/specs/runtime-bridge/spec.md` to bodies outside `fused-reductions`' coverage. Verify: `openspec validate torch-runtime-bridge` and `openspec validate fused-reduction-bridge` pass.

## 3. The replaying `ReduceArgs` (design 1–4, 6, 8)

- [x] 3.1 Expose the native crate's body, index and description-validation emitters as a small public API. Link the native crate from the bridge crate, and align CubeCL features so `cargo tree -d` shows one CubeCL. Verify: both crates build, clippy is clean, and the native crate's tests and `native_matrix` output are unchanged.
- [x] 3.2 Copy Burn's `FusedReduceArgs`, state and `reduce_kernel_fused` launch into the bridge, and replace `fuse_on_read`/`fuse_on_write` with emission of the recorded ops through `intrinsic!`. Inputs are a sequence of typed global buffers. The body is comptime configuration. The offset is decoded through the recorded layout. The body is emitted per lane for `SizeIn > 1`. Any CubeCL or CubeK change it needs goes into `sources/` with a `sources/NOTES.md` entry. Verify, as a replay and index check only (design 9): a bridge-level test runs the four reference kernels with each CubeK routine (Unit, Plane, Cube, inferred) on small-integer inputs, so every sum is exact in any order, plus a kernel with two outer-scope stores of the same reduction (both outputs written). Every output must equal the float64 reference exactly, and a guard region shows nothing outside the outputs is written. Numerical acceptance is group 5's band, not this test.
- [x] 3.3 Add the `bridge_fused_reduce` entry point. It takes the body, the layout, the buffers, the routine and the numerics policy (contraction, division precision) as the plain bridge does. Verify: a PTX check shows the policy's division instruction in an epilogue with a division, and the plain sum bridge's tests still pass.

## 4. Selection (design 7)

- [x] 4.1 Add `layouts` to the persisted selection's `key_data` (it starts deciding candidates here; adding it earlier only churned 70 manifest records). Add the fused kind's catalog entries (Unit, Plane, Cube, each inferred) and its launcher in `bridged.py`. The launch check comes from the frozen plan's contract, as for plain sums. Verify: for each reference graph under `first_use`, the candidate set includes the three fused candidates (spec scenarios "Split weight gradient" and "Unsplit column reduction"), and RMSNorm forward and input gradient show the refusal reason. The compiled gradients match eager float64 with the strict candidate checks passing (exactness is 3.2's test: RMSNorm's rsqrt makes no input exact). Done: `test_fused_reduce_selection.py`.
- [x] 4.2 Re-record the corpus manifest after reviewing the check's diff. Only kernels the coverage reason admits may change, and each change only adds candidates or selections. Verify: the reviewed diff is summarized in the group's commit message.

## 5. Measurement against Triton (spec "Triton floor")

- [x] 5.1 Add the reference graphs to the band's reference cases and run the band with each fused candidate pinned on the 3080 and 3090. Verify: the verdicts are in `results/fused-reduction-bridge.md`, and every candidate is inside the band or its failure is recorded with a cause.
- [x] 5.2 Pinned ncu timing of each fused candidate against the Triton kernels, at fixed clocks, on the 3080 and confirmed on the 3090. Record CubeK's inferred blueprint and vector size per case. Decide per-lane against vector-typed emission from these numbers (design 6). Verify: the table and decision are in the results file. Done on the upgraded tile-stack `cubek-reduce` (`stage3-timing-fused-{3080,3090}-post.json`, `results/fused-reduction-bridge.md` §3.2): `cubek_rule` reaches 1.03–1.08× Triton across all 4 workloads on both GPUs (1.87–3.56× faster than `native_default`), keeping per-lane emission with hoisted `u32` coordinate decoding.
- [x] 5.3 First-call cost of the reference graphs with the fused kind offered against withdrawn, and against Triton, using `stage3_qualify.py timing`. Verify: the table is in `results/fused-reduction-bridge.md` §3.2 (`cubek_rule` cuts cold first call from 2.4–7.8 s down to 1.37–1.65 s via zero-tuning `tuning_bypass`; `optimizer` scoreboard first step drops 99.5 s → 81.9 s).

## 6. Records

- [x] 6.1 Update `docs/architecture.md`'s "Where we are" table with what the ecosystem path now covers and the measured result. Update bead records: keep `zah.11` (cold first-call 2–3× Triton + non-sum/pointwise/reduce_broadcasted) and `17v` (warm host dispatch 2–4× Triton) explicitly open, and preserve candidate-level non-selected findings on `zah.7`/`zah.9`/`zah.11.1` (while `cie` stays closed as `tile_row_sum` is retired). Verify: `bd show zah.11 zah.7 zah.9 zah.11.1 17v`.
- [x] 6.2 Final pre-merge qualification & reproducibility pass (`results/fused-reduction-bridge.md` §3.4): full 40/40 plain `welford_reference` corpus PASS (`stage3-band-plain-full40-3080.json`); 44/44 live 4-family sweep PASS (`stage3-band-families-3080.json`, incl. 12/12 live `HypercubeLastArrival` at `0.56–1.20×` Triton in `stage3-timing-hypercube-3080.json`) after pairwise oct-tree in `unit/base.rs` and `MIN_HYPERCUBE_EXTENT = 32_768` in `select.rs`; dynamic 4-family transition test; 9/9 varied non-RMSNorm fused prologue/epilogue pytest cases PASS (`0.59–1.15×` Triton on 7 benchmarked in `stage3-varied-fused-3080.json`); `stage3_qualify.py` reproducible `native_default` withdrawal and execution verification; 1,515/1,515 CubeK CUDA ecosystem tests (`680` microkernel + `835` reduce) PASS.

## Workflow follow-up

- Archive after review, once torch-runtime-bridge is archived (its `runtime-bridge` spec must exist in `openspec/specs/` first).
