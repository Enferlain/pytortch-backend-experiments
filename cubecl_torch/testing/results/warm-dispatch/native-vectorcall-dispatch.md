# Native PEP 590 Vectorcall Fast Dispatch — Dual-GPU Qualification Report (`native-vectorcall-dispatch`, bead `eza`)

- **Authoritative raw artifacts:**
  - Dual-GPU `dispatch_benchmark.py --with-triton`: [`eza-dispatch-3080.json`](eza-dispatch-3080.json), [`eza-dispatch-3090.json`](eza-dispatch-3090.json)
  - Dual-GPU matmul/conv templates, 8-layer async blocks, `44m` policy A/B, and 4-layer MLP+LN training step: [`eza-async-44m-3080.json`](eza-async-44m-3080.json), [`eza-async-44m-3090.json`](eza-async-44m-3090.json) via reproducible harness [`eza_async_and_44m_bench.py`](eza_async_and_44m_bench.py)
  - Representative scoreboard validation (`optimizer`, `fullgraph=True`, `mode="reduce-overhead"`, `PYTHON_GIL=0`): [`eza-scoreboard-optimizer-3090.json`](eza-scoreboard-optimizer-3090.json)
- **Scope:** Thin, free-threaded (`Py_MOD_GIL_NOT_USED`) PEP 590 vectorcall C++20 extension (`cubecl_torch/native/fast_dispatch/`) consuming immutable Python-precomputed execution contracts across all warm launch families: native PTX (`LoadedKernel`, `CompiledKernel`, `AutotunedKernel`), bridged/fused/composed reductions (`BridgedKernel`, `FusedKernel`, `ComposedKernel`), `BridgedScanKernel`, `BridgedSortKernel`, and matmul/conv templates (`matmul_runtime`, `conv_runtime`). Zero GPU microkernel/PTX changes; unseen dynamic-shape miss optimization remains separate (`lm1`) and 4-thread CubeCL server mutex contention remains separate (`zah.3`).

## 1. Dual-GPU Wrapper & End-to-End `torch.compile` Latency (`dispatch_benchmark.py --with-triton`, median µs)

Compared against pre-`eza` (`warm-dispatch.md`, commit `90a532f63`) and matched Inductor+Triton (`--triton-python /home/imi/Projects/sd-scripts/.venv-wsl/bin/python`, which re-enables the GIL; CubeCL keeps `gil_enabled = False`):

| Workload | 3080 Wrapper (prev → **eza**) | 3080 E2E (prev → **eza** / Triton) | 3090 Wrapper (prev → **eza**) | 3090 E2E (prev → **eza** / Triton) |
| --- | ---: | ---: | ---: | ---: |
| `add_f32_static` (native PTX) | ~62 → **7.21** | ~167 → **89.39** / 71.29 | ~62 → **8.94** | ~167 → **67.45** / 68.43 (**0.986×**) |
| `add_f32_operand_scalar` | ~90 → **12.15** | — | ~90 → **7.64** | — |
| `row_sum_f32_static` (`BridgedKernel`) | 63.7 → **14.14** (**4.50×**) | 167.6 → **93.06** / 91.03 (**1.022×**) | 68.8 → **22.33** (**3.08×**) | 171.7 → **102.74** / 67.99 |
| `softmax_f32_static` (`ComposedKernel`) | 60.8 → **12.24** (**4.97×**) | 160.9 → **88.85** / 79.60 (**1.116×**) | 65.1 → **20.14** / 12.36 | 164.5 → **85.74** / 73.00 (**1.174×**) |
| `ln_welford_f32_static` (`ComposedKernel`) | 66.1 → **12.80** (**5.16×**) | 171.3 → **94.51** / 75.27 | 70.4 → **13.24** (**5.32×**) | 190.5 → **90.49** / 92.99 (**0.973×**) |
| `ln_welford_f32_dynamic_repeated` | 61.3 → **13.47** (**4.55×**) | 181.6 → **114.25** / 84.76 | 72.7 → **16.15** (**4.50×**) | 199.3 → **100.65** / 110.44 (**0.911×**) |

Key observations:
- Every warm wrapper now beats raw `ctypes` FFI (`add_f32_static` **7.21 µs** vs `stage5_launch_add` ctypes **9.26 µs**; `row_sum` **14.14 µs** vs `bridge_reduce_launch_static_prepared` ctypes **18.29 µs**; `softmax` **12.24 µs** vs `bridge_composed_reduce_launch_static_prepared` ctypes **21.33 µs** on RTX 3080) because C++ eliminates `ctypes` marshaling in addition to Python validation overhead.
- Frontend dispatch overhead above `cuLaunchKernel` / Rust prepared launch is ~1–3 µs while preserving full per-invocation tensor/scalar/layout/bounds/alignment/aliasing contract checks and `PYTHON_GIL=0`.
- **4-thread GIL-off aggregate throughput:** `add_f32_static` reaches **5.91 µs/launch** (**169.2k launches/s**) on RTX 3080 and **8.63 µs/launch** (**115.8k launches/s**) on RTX 3090. Bridged reductions remain bounded by the CubeCL server mutex (~67–76 µs/launch aggregate, tracked in `zah.3`).

## 2. Matmul & Conv2d Prepared Templates (`TemplateDispatcher`, `FAST_DISPATCH=0` → `1`, median µs)

Measured via [`eza_async_and_44m_bench.py`](eza_async_and_44m_bench.py) (705/705 warm launches on C++ fast path, 1 cold fallback):

| Benchmark | RTX 3080 (`FD=0` → **`FD=1`**) | RTX 3090 (`FD=0` → **`FD=1`**) |
| --- | ---: | ---: |
| `matmul_standalone_wrapper` (`256×512×512` BF16) | 41.60 → **26.34** (**1.58×**) | 42.09 → **24.05** (**1.75×**) |
| `matmul_fused_e2e` (`addmm + silu + res` BF16) | 166.82 → **114.24** (**1.46×**) | 164.15 → **133.62** (**1.23×**) |
| `conv_standalone_wrapper` (`2×64×32×32`, `3×3` CL BF16) | 93.30 → **55.09** (**1.69×**) | 74.74 → **59.18** (**1.26×**) |
| `conv_fused_e2e` (`conv2d + bias + silu + res` CL BF16) | 202.81 → **124.15** (**1.63×**) | 195.26 → **123.77** (**1.58×**) |

## 3. Multi-Layer Async Workloads, Training Step, and Bead `44m` Policy Re-evaluation

### 8-layer async pointwise + LayerNorm (`8× (add + LN)`, `(32, 1024)` FP32)
- RTX 3080: `FD=0` 494.50 µs → `FD=1` **197.55 µs** (**2.50× faster**; Triton 111.94 µs)
- RTX 3090: `FD=0` 611.35 µs → `FD=1` **242.66 µs** (**2.52× faster**; Triton 111.77 µs)

### 8-layer async fused matmul block (`8× (silu(addmm(b, x, w)) + x)`, `H=1024` BF16) — Bead `44m`
Before `eza`, switching non-CUDA-graph default matmul policy to conservative (`cuBLAS + CubeCL epilogue`) regressed `B=256` wall time badly (1022–1178 µs vs ~625 µs fused) because ~60–110 µs Python dispatch per epilogue launch dominated. With `eza` (`FD=1`), epilogue launch overhead drops to ~7–14 µs and overlaps asynchronously behind cuBLAS on the GPU:

| Mode & Batch | RTX 3080 `default` (`cuBLAS+epi`, `FD=0`→**`FD=1`**) | RTX 3080 `forced_fused` (`FD=1`) | RTX 3080 Triton | RTX 3090 `default` (`cuBLAS+epi`, `FD=0`→**`FD=1`**) | RTX 3090 `forced_fused` (`FD=1`) | RTX 3090 Triton |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager `B=256` | 1178.47 → **407.19** (**2.89×**) | 484.02 | 427.47 (**0.95×**) | 1022.15 → **410.82** (**2.49×**) | 489.27 | 427.13 (**0.96×**) |
| CUDA Graph `B=256` | **193.67** | 294.68 | 211.08 (**0.92×**) | **198.32** | 302.64 | 202.30 (**0.98×**) |
| Eager `B=1024` | 1047.85 → **445.61** (**2.35×**) | 987.10 (**2.22× slower**) | 840.12 (**0.53×**) | 979.96 → **455.10** (**2.15×**) | 816.52 (**1.79× slower**) | 439.64 (**1.04×**) |
| CUDA Graph `B=1024` | **418.86** | 730.80 | 408.57 (**1.03×**) | **333.93** | 826.89 | 341.25 (**0.98×**) |

**Policy decision (`44m` Part 1 resolved):** Updated `should_fuse_matmul_epilogue_default` in `cubecl_torch/inductor/templates.py` to keep non-CUDA-graph default matmul policy conservative — fusing in default mode only for proven small batched BMM (`b > 1, m/n/k <= 128` in `fp16`/`bf16`) and tiny-M eager decode (`m <= 16` in `fp16`/`bf16`), while routing medium/large GEMMs to `cuBLAS + fast-dispatched CubeCL epilogue` in default mode and deferring general GEMM fusion to competitive `max-autotune`. Under this policy, CubeCL matches (within 4%) or beats Inductor+Triton on **every** 8-layer async matmul configuration across both RTX 3080 and RTX 3090 (while keeping `PYTHON_GIL=0`). Part 2 of `44m` (Blackwell `max-autotune` CubeK matmul microkernel gap) remains open on `44m`.

**Kill-switch scope (`CUBECL_TORCH_FAST_DISPATCH=0`):** Setting `CUBECL_TORCH_FAST_DISPATCH=0` restores the pure-Python launch execution path for A/B diagnostics and rollback, but does **not** restore the previous pre-`44m` default matmul template selection policy.

### Representative training & scoreboard validation
- **4-layer BF16 MLP+LayerNorm training step (fwd+bwd+AdamW, `B=128, H=512`):** RTX 3080 `FD=0` 8.94 ms → `FD=1` **8.37 ms** (Triton 7.02 ms); RTX 3090 `FD=0` 8.50 ms → `FD=1` **7.73 ms** (Triton 6.47 ms), `gil_enabled = False`, finite loss.
- **`optimizer` scoreboard (`cuda:0` RTX 3090, `fullgraph=True`, `mode="reduce-overhead"`, `--on-reject fallback`):** `status = "ok"`, `coverage = {"cubecl": 5}` (5/5 regions accepted, 0 fallbacks), `config_deviations = []`, `gil = False` at every phase, `output_rel_l2_max = 4.39e-3` (matching Triton), `steady_gpu_ms = 71.47 ms`, `steady_wall_ms = 71.77 ms` (+0.30 ms CPU overhead), `peak_memory_gib = 0.643 GiB`.
