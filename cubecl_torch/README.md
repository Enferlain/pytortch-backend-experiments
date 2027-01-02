# cubecl_torch

The live CubeCL backend for PyTorch: a `torch.compile` backend built on Inductor, and
`torch.library` custom ops, both on one kernel runtime. It replaces the `stage5.backend`
subclass chain. The `stage*/` and `fp_hardening/` directories are frozen history (Stage 5
equivalence retired 2026-10-25): **fixes go only into this package**.

## Layers

Dependencies point downwards only; `testing/test_layers.py` enforces it.

| Layer | Contents |
| --- | --- |
| `runtime/` | `KernelArtifact` contract, contract-driven validation, capture-safe launch on the current stream (with per-device `_metadata_pool` isolation and parameter-only `cuda_ptx_write_words` metadata writes during CUDA graph capture), PEP 590 vectorcall native fast dispatch (`fast_dispatch.py` / `_fast_dispatch`, `CUBECL_TORCH_FAST_DISPATCH=0` kill-switch), version-verified CUDA 13.0 CCCL/CRT header discovery (`toolkit.py`), integrity-checked artifact cache, provenance check, opt-in tracing, GIL/Triton guard, and the in-process CubeCL/CubeK runtime bridge (`bridge/`, including `matmul.py` and `conv.py`) |
| `compiler/` | descriptor validation, schema-5 packets, indexing model, physical plans, Rust/NVRTC adapter, descriptor-to-contract binding, the sources' recorded state (`source.py`) |
| `inductor/` | `install()` (pinned overlay), `compile_backend` (`mode="default"\|"reduce-overhead"\|"max-autotune"\|"max-autotune-no-cudagraphs"`, validated CUDA-graph and `max_autotune`/`max_autotune_gemm` `options`, `.reset()`, serialized compiler service `_COMPILE_LOCK` / `compiler_lock()` for mid-run forward & lazy AOT backward compilation), and `configure_backend(...)` (`backend`); admission at backend selection, pre-fusion and fusion with the shared op table (`admission`); explicit strict/graceful fallback policy, decoupled CPU dispatch policy, Gate A/B eligibility, `EagerFallbackOutputCode`, and 5-way `FallbackRecorder` (`fallback.py`); targeted Pass 1 pre-lowering and bounded Pass 2 origin-guided ATen `FallbackKernel` recovery (`node_fallback.py`); the Inductor kernel, ops handler and scheduling (`codegen`); deferred matmul (`mm`/`addmm`/`bmm`/`baddbmm`) and native NHWC `conv2d` (`fwd`/`dX`/`dW`) templates with fused epilogues and thread-local-capture `max_autotune` (`templates.py`, `matmul_runtime.py`, `conv_runtime.py`, `choices.py`); generic CubeK candidate integration (`bridged.py`, `operand_layout.py`); candidate legality, reduction policy, legacy plans, capture-safe & OS-TID-scoped adaptive-budget CUPTI first-use tuning, deterministic 16B pointwise and warp-coalesced 2D column-reduction (`coalesced_columns` / TwoSum `coalesced_columns_compensated` with single-pass layer & pre-store fusion, `4z8.41`) selection, and PTX-free bridged contract validation (`tuning.py`, `timing.py`, `availability.py` — per-process `source.check()` cache assumes native builds/sources stay fixed within a process; rebuilding requires a fresh process) |
| `ops/` | `torch.library` registration over artifacts; proof op `cubecl_torch::sin_plus_one` |
| `native/` | Rust descriptor compiler (`cubecl-torch-compiler`), CUDA driver launcher, free-threaded PEP 590 vectorcall C++20 fast-dispatch extension (`native/fast_dispatch/`, consuming immutable Python-precomputed execution contracts with pinned PyTorch 2.14 interop), and in-process runtime bridge (`native/bridge/`, driving unified `cubek-compose` `CompiledComposeLaunch` across `cubek-reduce` via generic `ReduceCandidate` + `fusion.rs` and `ComposeCandidate` + `composed/`, `cubek-matmul` via `matmul.rs` + `matmul_ffi.rs`, `cubek-convolution` via `conv.rs` + `conv_ffi.rs`, `cubek-scan` via `scan/` + `scan_ffi.rs`, and `cubek-sort` via `sort/` + `sort_ffi.rs`); built from `sources/cubecl` and `sources/cubek` |
| `testing/` | tiered pytest suite (`test_*.py`, `conftest.py`, `fixtures.py`), structural manifest (`manifest_check.py`), live contract/coverage inventories, and standalone qualification/timing/reference harnesses (`harnesses/`: `stage3_qualify.py`, `composed_qualify.py`, `dispatch_benchmark.py`, `equivalence.py`, `native_matrix.py`, etc.) |

The descriptor compiler in `native/src/`. The JSON `schema` numbers (1–5) are data-format
versions; `main.rs` dispatches on them.

| Module | Contents |
| --- | --- |
| `main.rs` | CLI: reads a descriptor, builds the kernel, writes `kernel.cu`/IR/manifest; offline codegen probe routes |
| `plan.rs` | schema 5: physical-plan validation (Rust legality layer) and dispatch to the builders below |
| `semantic/` | the semantic op layer every schema shares: index expressions, op validation (`validate.rs`), scalar replay into IR (`emit.rs`) |
| `ir.rs` | IR helpers: storage dtypes, constants, guarded branches, indexed and vector pointers |
| `pointwise/` | `physical` (schema-5 scalar/vector plans), `column` (bounded column plan), `scalar` (frozen scalar256, schemas 2 and 4), `minimal` (schema 1) |
| `reduction/` | `combiner` (`sum`, `prod`, `max`/`min`, `fmax`, `any`, `xor_sum`, Welford, 1-/2-operand `online_softmax_reduce`, and 6 `arg*` variants across floats, integers, and `bool`), `analysis` (schema-3 validation, dependency closures), `emit/` (the cooperative emitter for every strategy: `mod.rs`, `chains.rs`, `combine.rs`, `CodegenOptions` probes), `vector` (vector loads, unit-stride proof) |
| `effects.rs` | schema 4: Philox RNG, checked indirect addressing, atomics |
| `require.rs` | the device-trap precondition op used by indirect addressing |
| `lib.rs` | C ABI metadata serialization used by the launcher |

## Environment

Everything runs in the isolated free-threaded venv, `.venv` (CPython 3.14t, no Triton,
PyTorch symlinked from the pinned wheel). Run from the repository root with that interpreter.

The artifact cache root is resolved in this order: `cubecl_torch.runtime.cache.configure(path)`,
then `CUBECL_TORCH_CACHE_DIR`, then `$XDG_CACHE_HOME/cubecl_torch` (`%LOCALAPPDATA%` on
Windows). Set `CUBECL_TORCH_TRACE=1` to record bounded evidence events, or
`CUBECL_TORCH_FAST_DISPATCH=0` to disable the native PEP 590 vectorcall fast-dispatch
extension and run pure-Python launch dispatch for A/B diagnostics (restores the Python
launch execution path only; it does not revert the conservative post-`44m` default
matmul template selection policy).
`CUBECL_TORCH_COMPILER`, `CUBECL_TORCH_LAUNCHER`, `CUBECL_TORCH_METADATA_LIB` and
`CUBECL_TORCH_NVRTC` override the native compiler binary, launcher library, metadata library
and NVRTC library; their digests are part of every artifact key.

## Numerics

Inductor+Triton is the floor, not the target: never measurably worse than Triton, and a proven,
material improvement is kept even where Triton differs (bead `4z8.17`). With default Inductor
config:

- FP16/BF16 math inside a fused kernel runs in FP32 and rounds once, at storage.
- A cast to FP16/BF16 you wrote in the graph (`x.to(torch.bfloat16)`, `.half()`, autocast) always
  rounds; Triton drops it. A cast a decomposition inserts (the result dtype of `std`, `var`)
  follows Triton and stays in FP32 inside fused code, as does a low-precision reduction result
  that a fused consumer reads.
- NVRTC contracts multiply-add pairs into FMA (`--fmad=true`), as Triton does.
- FP32 division and reciprocal use `div.full` (up to 2 ulp), as Triton does; correctly
  rounded division costs up to ~10% in division-bound kernels for an immaterial gain.

Inductor's default `emulate_precision_casts_on_saved_tensors` still rounds a low-precision
result saved for backward, so forward and backward see the same value.
`torch._inductor.config.emulate_precision_casts = True` restores eager's per-operation
roundings and turns contraction off; `torch._inductor.config.eager_numerics.division_rounding
= True` makes division correctly rounded. Both are the Triton switches, captured at codegen
into `compiler.nvrtc.Numerics`, part of every artifact key; Stage 5 ran with both on.

## Commands

Build the native pieces from `sources/cubecl` and `sources/cubek`, the CubeCL and CubeK we develop
in this repository ([`sources/NOTES.md`](../sources/NOTES.md): what we changed, upstream updates,
our forks). The build records each source's state (upstream revision, committed tree, and a digest
of uncommitted changes) in `native/target/source-state.json`; artifact provenance carries it, and
the backend refuses to compile once the sources differ from it, so rebuild after editing them.

```bash
cubecl_torch/native/build.sh
```

Run the tests. `CUBECL_TORCH_SLOW=1` adds the native FP-rewrite suite, which builds `cubecl-llvm`.
`CUBECL_TORCH_GPU_TRAPS=1` adds `test_device_bounds_trap`, whose kernels trap on out-of-bounds
indices on purpose: under WSL each case stalls the GPU (the display, on `cuda:0`) while Windows
records a watchdog live dump. Run it when changing indirect indexing or bounds checks, ideally on a
GPU nothing else is using:

```bash
.venv/bin/python -m pytest cubecl_torch/testing
CUBECL_TORCH_SLOW=1 .venv/bin/python -m pytest cubecl_torch/testing -k rust_suite
CUBECL_TORCH_GPU_TRAPS=1 .venv/bin/python -m pytest cubecl_torch/testing -k device_bounds_trap
```

Use the backend:

```python
import functools
from cubecl_torch.runtime import guard

guard.install()  # optional: GIL/Triton evidence, before torch
import torch
import cubecl_torch.inductor

cubecl_torch.inductor.install()  # before anything imports torch._inductor
# Strict mode (default, fail-fast for qualification), CUDA graphs, or max-autotune:
f_strict = torch.compile(fn, backend=cubecl_torch.inductor.compile_backend)
f_graphs = torch.compile(
    fn, backend=cubecl_torch.inductor.compile_backend, mode="reduce-overhead"
)
f_autotune = torch.compile(
    fn, backend=cubecl_torch.inductor.compile_backend, mode="max-autotune-no-cudagraphs"
)

# Graceful GIL-free fallback + decoupled CPU policy + 5-way provenance
# (use configure_backend so torch._dynamo.reset() also resets CUDA graph trees):
recorder = cubecl_torch.inductor.FallbackRecorder()
f_graceful = torch.compile(
    fn,
    backend=cubecl_torch.inductor.configure_backend(
        fallback="graceful",  # "strict" (default) | "graceful"
        cpu_policy="auto",  # "strict" | "auto" | "aten" | "cpp"
        provenance=recorder,
    ),
)
```

Manifest, the structural gate over the 168-case Stage 5 corpus. After a change, `check` reports
which cases, regions and files changed. Re-record only after reviewing every difference
(`record` compiles the corpus with this package):

```bash
.venv/bin/python -m cubecl_torch.testing.manifest_check check --jobs 6
.venv/bin/python -m cubecl_torch.testing.manifest_check record --jobs 6
```

The corpus is mostly sums. `native_matrix` byte-compares two compiler binaries over a reduction
matrix the corpus doesn't reach: every schema-5 reduction plan for sum, max and Welford over
float32/bfloat16, final9 and every `cpp-probe-*` route (seconds, no GPU). A binary against itself
checks determinism across processes (the suite does this); for a refactor or CubeCL upgrade,
build the old revision in a worktree with its own `CARGO_TARGET_DIR` and compare:

```bash
.venv/bin/python -m cubecl_torch.testing.harnesses.native_matrix OLD_BIN \
    cubecl_torch/native/target/release/cubecl-torch-compiler
```

To see what an upgrade changed in the corpus, compile the cases the manifest check names with
each binary (`CUBECL_TORCH_COMPILER=OLD_BIN` for the old one, and
`manifest_check check --names ... --work DIR`), pair artifacts by `physical-plan.json`, and
compare their files. PTX can change with identical IR when NVRTC allocates registers
differently; `python -m cubecl_torch.testing.ptx_equivalence OLD.ptx NEW.ptx` checks that two
files differ only that way (conservatively: anything it cannot place reads as a difference).

Structural equivalence against the Stage 5 backend was retired when CubeCL moved past `6bba5fdf`
(2026-10-25): the frozen Stage 5 side refuses any other CubeCL checkout. Its last full result was
336/336 identical at `6bba5fdf`; the manifest carried that state over unchanged.

Warm per-launch host overhead against Stage 5, and regeneration of the gate contract inventory:

```bash
.venv/bin/python -m cubecl_torch.testing.harnesses.host_overhead \
    --out cubecl_torch/testing/results/host-overhead.json
.venv/bin/python -m cubecl_torch.testing.contract_inventory
```

## Running the checks

Tests are organized into explicit pytest tiers in `pyproject.toml` and `cubecl_torch/testing/conftest.py`
(`cpu`, `gpu_core`, `gpu_full`, plus capability markers `virtual_arch`, `multi_gpu`, `slow`, `gpu_traps`,
`triton_ref`), enforced by `test_suite_organization.py`. Use the unified runner `scripts/test.py`
to run Python pytest + Rust crates (`native`, `native/bridge`, `sources/cubecl`, `sources/cubek` with
automatic `CUDA_PATH`/`LD_LIBRARY_PATH` from `runtime.toolkit`) + local `compute-sanitizer`:

```bash
.venv/bin/python scripts/test.py list                  # tier summary & wired Rust suites
.venv/bin/python scripts/test.py cpu --lint            # fast CPU pytest + ruff/cargo fmt/clippy + Rust CPU tests
.venv/bin/python scripts/test.py gpu-core              # core GPU pytest (-m gpu_core) + bridge & cubecl-cuda Rust tests
.venv/bin/python scripts/test.py gpu-full              # full pytest + all Rust tests + manifest_check
.venv/bin/python scripts/test.py sanitizer --device 3080  # local compute-sanitizer memcheck + synccheck probe
```

Or invoke pytest directly with `-n 4` (about 7 minutes full suite with four workers, ~15–20 s for `-m cpu`,
against 18 minutes serially):

```bash
.venv/bin/python -m pytest -q -n 4 -m cpu cubecl_torch/testing
.venv/bin/python -m pytest -q -n 4 -m gpu_core cubecl_torch/testing
.venv/bin/python -m pytest -q -n 4 cubecl_torch/testing
```

Approximate durations on this machine: manifest check and record about 10 minutes each
(`--jobs 6`, the most RAM-hungry steps, around 20 GB in WSL), the Welford band sweep
3–6 minutes per GPU and the Welford timing about 16 minutes per GPU. Run GPU jobs one at a time,
and never rebuild the native pieces (`native/build.sh`) while one runs: the compiler binary's
digest is part of every artifact key, so a mid-run rebuild mixes kernels from two compilers.
Tests leave gigabytes in `/tmp/pytest-of-$USER`; delete it after heavy runs.

Style checks, clean before every commit (ruff settings in the root `pyproject.toml`, clippy at its
default lint set with warnings as errors). They take seconds and need no GPU:

```bash
ruff format --check . && ruff check .
cargo fmt --manifest-path cubecl_torch/native/Cargo.toml --check
cargo fmt --manifest-path cubecl_torch/native/bridge/Cargo.toml --check
cargo clippy --manifest-path cubecl_torch/native/Cargo.toml --all-targets --locked -- -D warnings
cargo clippy --manifest-path cubecl_torch/native/bridge/Cargo.toml --all-targets --locked -- -D warnings
```

`ty check` is configured in `pyproject.toml` too, but is not a gate until its findings are
resolved (bead `ecm`). Formatting or lint fixes in `native/` change the compiler binary's digest,
so caches rebuild; confirm with the manifest check that generated kernels did not change.

## GPUs on this machine

CUDA orders devices fastest first, `nvidia-smi` by PCI bus, so the indices are swapped:
`cuda:0` is the RTX 3090, which drives the display, and `cuda:1` is the RTX 3080 (`nvidia-smi`
index 0). Anything that does not pick a device runs on the 3090. Pin a device by name
(`--gpu 3080` in the timing tools) or with `CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=<nvidia-smi index>`. Time on the 3080; check important results on both.
Clocks swing between 210 and 1710 MHz: a timing script must warm the GPU (the timing tools run
a matmul loop first) or it reports kernels several times slower than they are.

## Comparing with Triton

Triton runs only in the reference environment, `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`
(set `PYTHONPATH` to the repository root for scripts outside the package). Use a fresh
`TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` when capturing:

- Generated source: `torch._inductor.utils.run_and_get_code(compiled, *args)`.
- PTX and cubin: the `*.ptx` files under `TRITON_CACHE_DIR`.
- The launch configuration Triton actually chose (`XBLOCK`, `R0_BLOCK`, `num_warps`): wrap
  `torch._inductor.runtime.triton_heuristics.CachingAutotuner.run` and read
  `self.launchers[i].config`. It differs between static and dynamic shapes (LayerNorm
  4096×1280: `R0_BLOCK` 2048 static, 1024 dynamic), and that changes the arithmetic.

Compare at matched settings and kernel to kernel (comparing each fused CubeCL kernel against
Triton's corresponding kernel, as well as whole-graph totals). The reference generators (`testing/harnesses/welford_reference.py`, `testing/harnesses/extrema_reference.py`) store
Triton's results, so accuracy runs need only this venv. `testing/harnesses/welford_band.py` decides accuracy per
reduced row (sign test plus paired mean difference, p < 0.01, no tolerance margin);
`testing/harnesses/welford_timing.py` alternates backends in separate processes and records per-kernel times.

## Reduction plans

The catalog (`compiler/plan.py`) and its policies (`inductor/legality.py`), as measured against
Triton in `testing/results/wide-reduction-workgroups.md`:

- **512-unit plans** (`plane_shared` at widths 1, 2 and 4; Welford 8-wide and lane-accumulator
  variants; `shared_tree_compensated`) are offered for rows of at least 2048 elements, where
  Triton runs 16 warps (`wide_plan_reason`). Below that, every unit would hold little work.
- **Welford rows** use Triton-shaped plans (`welford_plan_reason`). Rows longer than 2048 keep
  the shaped plans with the most lanes, and float32 rows there keep one accumulator per vector
  lane (`private_merge = "lanes"`), Triton's order.
- **Long-row sums.** A sum-only kernel over more than 4096 elements admits only the compensated
  plans (uncompensated ones were outside Triton's band on float32 rows). A kernel whose loads and
  stores are all 16-bit keeps every plan (`sixteen_bit_rows`).
- **Variance.** A direct 16-bit `var`/`var_mean` of 1024 to 32768 unsplit elements lowers to two
  sums, as Inductor does for Triton (`backend._install_two_step_variance`). LayerNorm and
  GroupNorm upcast first and keep Welford.
- **Per-element pass.** A vector row plan runs its per-element pass on vectors, unless a
  per-element store is not a float store along the row. Its loads of data the reduction already
  read are streaming (`ld.global.nc.L1::evict_first`); the reduction pass's loads of that data
  are retained (`ld.global.L1::evict_last`), as Triton marks them. Both hints come from the
  CubeCL patch (`LoadOp::set_streaming` / `set_retained`).
- **Access validation.** `descriptor["validate_reads"]` (tests only) reports any load or store
  past its buffer.

## Inspecting CubeCL kernels and plan choices

With `CUBECL_TORCH_CACHE_DIR` set to a fresh directory, each compiled kernel is under
`artifacts/<key>/` (`kernel.cu`, `kernel.ptx`, `cubecl.ir`). First-use tuning writes
`tuning/<key>/selection.json`: every candidate's per-round timing samples, the winner and each
rejected plan with its reason. Early rounds can be inflated 2–5× (bead `sil.1`), so read the
rounds before trusting a selection. Tests and the timing tool pin a plan by replacing
`tuning.AutotunedKernel.select`.

Plan legality has two layers that must agree: Python (`inductor/legality.py`,
`structural_reason` / `numerical_reason`, which also checks the actual tensors' alignment and
strides) and Rust (`native/src/plan.rs`). Check both before building on a plan. A
selection policy that is about accuracy, not memory safety, belongs in `candidates()`, not in
`reason()`, which is also the launch-time contract. New plans for one reduction family go in
their own catalog (as `plan.welford_catalog()`), so the manifest's candidate lists for other
families stay unchanged.

`ncu` works under WSL. Scope it to one call with an NVTX range:
`ncu --nvtx --nvtx-include "target/" --section SpeedOfLight --section Occupancy --section LaunchStats --csv --page details <python> script.py`,
with the measured call wrapped in `torch.cuda.nvtx.range_push("target")` / `range_pop()`.
Nsight Compute fixes clocks, so its durations differ from CUPTI's; use it to compare kernels
under identical conditions (achieved occupancy, waves per SM, DRAM throughput).

## Cloud GPU and cross-architecture qualification

For architectures not installed locally (Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_100`/`sm_120`):

- **Scoped local extrapolation (`$0`, seconds):** run
  `.venv/bin/python -m pytest -v cubecl_torch/testing/test_virtual_arch_extrapolation.py`
  and `cargo test --manifest-path sources/cubek/Cargo.toml -p cubek-reduce kernels::select::tests`
  when modifying architecture-sensitive selection, split-threshold, cache-hint, or scan/atomic code.
  They exercise virtual `DeviceProperties` across 58–188 SMs (`sm_86`/`sm_89`/`sm_90`/`sm_100`/`sm_120`)
  and offline NVRTC compilation across `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_120a`.
- **Ephemeral cloud silicon runs:** `Dockerfile.cloud-qual` builds a layered Ubuntu 24.04 + CUDA 13.0
  image locally (reusing the cached base layer), dry-runs on the local RTX 3080, pushes to a temporary
  regional Artifact Registry repo, runs `scripts/cloud_qualify.py` on Cloud Run Jobs (or Spot GCE for
  locked clocks/`ncu`), uploads compact bundles to GCS, and deletes the Artifact Registry repo immediately
  so idle spend stays `$0.00`. Saved bundles live under `cubecl_torch/testing/results/cloud/`.
- **Separate verdicts:** `scripts/cloud_qualify.py` reports `execution_status`, `correctness_status`
  (independent magnitude-invariant RMS/epsilon FP64 contract + nonfinite + dynamic transitions +
  standalone Stage 1), `triton_band_status` (comparative Triton-relative band preserved verbatim as
  `pass` / `advisory_drift` / `fail`), and `evidence_status` (`complete` / `partial` / `incomplete`).
