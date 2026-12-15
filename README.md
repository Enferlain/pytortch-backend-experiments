# CubeCL Backend for PyTorch (`cubecl_torch`)

A `torch.compile` (TorchInductor) GPU backend and custom-op runtime built on [CubeCL](sources/cubecl) and [CubeK](sources/cubek), targeting **free-threaded CPython 3.14t with the GIL disabled** (no Triton dependency) while holding **Inductor + Triton as the floor for both accuracy and speed**.

## Current Status

- **First 100%-CubeCL-accepted real training model (`moss_image`):** Forward + backward compiles with `cubecl 1 / rejected 0 / graph_breaks 0`, executes 58 generated CubeCL kernels (matching Triton's 58), runs **155.3 ms/step** (**0.90× eager**, **1.05× Triton**), matches VRAM (4.1 GiB) and gradient accuracy (0 non-finite grads), and keeps the **GIL off** throughout. See [`cubecl_torch/testing/results/transcendental-float-math/transcendental-float-math.md`](cubecl_torch/testing/results/transcendental-float-math/transcendental-float-math.md).
- **Warm native dispatch:** Prepared-handle CUDA bridge launches reach **18.7 µs** on dynamic composed Welford reductions (within ~3.7 µs of Triton's compiled C launcher) and **8.9 µs** on pointwise kernels; `optimizer` scoreboard runs at **0.99× Triton**. See [`cubecl_torch/testing/results/warm-dispatch/warm-dispatch.md`](cubecl_torch/testing/results/warm-dispatch/warm-dispatch.md).
- **Coverage & contracts:** 18 validated OpenSpec specifications in [`openspec/specs/`](openspec/specs/), 737 passing Python tests, 336-case structural manifest, and full op-family tracking in [`cubecl_torch/testing/coverage_inventory.md`](cubecl_torch/testing/coverage_inventory.md).

## Repository Layout

| Path | Role |
| --- | --- |
| [`cubecl_torch/`](cubecl_torch/) | Live CubeCL backend: `runtime/`, `compiler/`, `inductor/`, `ops/`, `native/` (Rust descriptor compiler, C driver launcher, CubeCL/CubeK CUDA bridge), and `testing/`. See [`cubecl_torch/README.md`](cubecl_torch/README.md). |
| [`scoreboard/`](scoreboard/) | Real-workload training coverage and timing harness (`moss_image`, `sdxl`, `anima`, `krea2`, `minimax_h3`, `cosyvoice3`, `optimizer`, `qwen_image21`, `wan22`, `kohaku_moss_ops`). See [`scoreboard/README.md`](scoreboard/README.md). |
| [`sources/`](sources/) | Tracked CubeCL and CubeK subtrees (`sources/LOCK.toml` for upstream pins, [`sources/NOTES.md`](sources/NOTES.md) for local changes and fork sync revisions). |
| [`openspec/`](openspec/) | Specification-driven contracts (`specs/`) and archived change proposals (`changes/archive/`). |
| [`docs/`](docs/) | System architecture ([`docs/architecture.md`](docs/architecture.md)) and archived research/audit notes (`docs/archive/`). |
| [`scripts/`](scripts/) | Environment setup utilities (e.g., [`scripts/isolate_python.py`](scripts/isolate_python.py) to build the Triton-free `.venv`). |

> Pre-consolidation exploration stages (`stage0`–`stage5`, `fp_hardening`, and their reports) are preserved in git history under tag `archive/pre-consolidation-stages`.

## Quick Start

```bash
# 1. Build native descriptor compiler, C launcher, and CubeCL/CubeK bridge
cubecl_torch/native/build.sh

# 2. Run the full test suite (isolated free-threaded 3.14t venv, no Triton)
.venv/bin/python -m pytest -q -n 4 cubecl_torch/testing

# 3. Verify the 336-case structural manifest
.venv/bin/python -m cubecl_torch.testing.manifest_check check --jobs 6

# 4. Run a strict real-workload scoreboard (e.g. MOSS Image)
.venv/bin/python scoreboard/run_all.py --workloads moss_image --paths eager,triton,cubecl
```

To recreate the isolated `.venv` on a fresh machine from an existing PyTorch 3.14t environment:

```bash
uv venv .venv --python 3.14t
python scripts/isolate_python.py /path/to/existing/site-packages
```
