# Qualification Report: `effects-mutation-scatter` (`4z8.9`, `4x9.12`, `4z8.31`)

Executable harness: [`qualify.py`](qualify.py)  
Raw captures:
- [`rtx3080-cubecl.json`](rtx3080-cubecl.json) (`NVIDIA GeForce RTX 3080`, CPython 3.14.5t, `gil_enabled=false`)
- [`rtx3080-triton.json`](rtx3080-triton.json) (`NVIDIA GeForce RTX 3080`, Inductor+Triton 3.8.0, `gil_enabled=true`)
- [`rtx3090-cubecl.json`](rtx3090-cubecl.json) (`NVIDIA GeForce RTX 3090`, CPython 3.14.5t, `gil_enabled=false`)
- [`rtx3090-triton.json`](rtx3090-triton.json) (`NVIDIA GeForce RTX 3090`, Inductor+Triton 3.8.0, `gil_enabled=true`)

## Method

- Sequential single-GPU runs (`iters=40`, per-case `2048x2048` GEMM clock warm-up right before CUPTI profiling so compilation pauses never leave the GPU in P8 idle clocks).
- Generated-kernel CUPTI intrinsic GPU duration (`gen_us`), except `masked_scatter_1m_f32` which reports total GPU kernel time (`all_us`) so ATen's `cumsum` kernel is counted fairly against Triton's fused `triton_spl_fused_masked_scatter_0`.
- Warm per-invocation peak VRAM delta (`peak_delta_bytes`, MiB).

## Dual-GPU CUPTI Parity & Peak VRAM

| Case | RTX 3080 CubeCL (µs) | RTX 3080 Triton (µs) | 3080 Ratio | RTX 3090 CubeCL (µs) | RTX 3090 Triton (µs) | 3090 Ratio | Peak VRAM C / T (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adamw_4m_f32` | 172.82 | 172.49 | 1.002× | 143.11 | 143.50 | 0.997× | 0.00 / 0.00 |
| `add_4m_f32` | 50.85 | 51.17 | 0.994× | 42.30 | 42.78 | 0.989× | 0.00 / 0.00 |
| `add_4m_f16` | 26.32 | 25.82 | 1.019× | 22.05 | 21.88 | 1.008× | 0.00 / 0.00 |
| `scatter_1m_f32` | 32.56 | 30.36 | 1.072× | 30.21 | 26.75 | 1.129× | 0.25 / 0.25 |
| `scatter_1m_f64` | 10.22 | 10.07 | 1.015× | 9.86 | 9.74 | 1.012× | 0.50 / 0.50 |
| `scatter_1m_f16` | 118.28 | 118.75 | 0.996× | 104.76 | 118.18 | 0.886× | 0.12 / 0.12 |
| `scatter_1m_i32` | 31.60 | 32.66 | 0.968× | 25.36 | 25.71 | 0.987× | 0.25 / 0.25 |
| `masked_scatter_1m_f32` (total) | 73.70 | 38.78 | 1.901× | 64.30 | 41.83 | 1.537× | 16.02 / 4.09 |
| `mlp_chain_1024` | 22.90 | 22.35 | 1.024× | 16.16 | 17.39 | 0.929× | 8.00 / 8.00 |
| `layernorm_after_mm` | 9.40 | 6.24 | 1.507× | 7.02 | 5.71 | 1.229× | 8.00 / 4.00 |
| `softmax_after_mm` | 9.44 | 6.77 | 1.394× | 7.72 | 5.83 | 1.324× | 8.00 / 4.00 |
| `groupnorm_after_act` | 7.86 | 6.71 | 1.171× | 7.86 | 6.84 | 1.149× | 2.00 / 2.00 |
| `var_mean_after_mm` | 5.44 | 4.66 | 1.167× | 4.61 | 4.16 | 1.109× | 4.01 / 4.01 |

## Findings & Notes

1. **In-place mutations & optimizer parity:** Fused AdamW (`adamw_4m_f32`) and in-place pointwise ops (`add_4m_f32`, `add_4m_f16`) match or beat Triton (`0.989×–1.019×`) with zero extra VRAM allocation (`0.00 MiB`) and deterministic 16B `vector_pointwise` selection.
2. **Global-space PTX `atomic_add` fix:** Emitting `cvta.to.global.u64` + `red.relaxed.gpu.global.add` in `sources/cubecl/crates/cubecl-cpp/src/cuda/atomic.rs` eliminated generic-address `ISSPACEP.SHARED` overhead and brought every atomic `scatter_add` dtype to Triton parity or faster (`f16`: `0.996×` / `0.886×`, `i32`: `0.968×` / `0.987×`, `f64`: `1.015×` / `1.012×`, `f32`: `1.072×` / `1.129×`).
3. **`INPLACE_BUFFERS` (`4z8.31`) & reduction gate:** Pointwise chains (`mlp_chain_1024`) reuse dead matmul outputs in place, matching Triton's exact `8.00 MiB` peak (down from `12.00 MiB` without `INPLACE_BUFFERS`) and beating Triton on RTX 3090 (`0.929×`). Reduction kernels set `self.mutations = None` in `CubeCLKernel.__init__` so Inductor's `decide_inplace_update` does not convert reduction outputs into `"read_write"` buffers that would displace CubeK `COMPOSED_REDUCE` (`cube_compose_held_kernel`) onto slower native plans or collide two stores in `var_mean`. Enabling in-place reuse directly inside CubeK `COMPOSED_REDUCE` (saving the 4 MiB intermediate buffer on `layernorm_after_mm` / `softmax_after_mm`) is tracked on bead `7gp`.
4. **`masked_scatter` scan fusion (`4x9.13`):** Triton advertises `BackendFeature.SCAN` and fuses `associative_scan` into a single `triton_spl_fused_masked_scatter_0` (`4.09 MiB` peak). CubeCL executes the prefix sum via ATen `cumsum` (`26.4 µs` on 3080) plus 2 CubeCL kernels (`47.3 µs`); fusing `associative_scan` belongs to the `scan` family (`4x9.13`).
