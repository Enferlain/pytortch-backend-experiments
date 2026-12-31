# Cloud Qualification Report — NVIDIA L4 (sm_89)

- **Timestamp (UTC):** `2026-12-31T17:10:18.503494+00:00`
- **Profile:** `standard`
- **GPU:** `NVIDIA L4` (`sm_89`, 58 SMs, 22563.1 MiB, warp=32)
- **PyTorch / CUDA:** `2.14.1+cu130` / `13.0` (GIL enabled: `False`, Triton in `.venv`: `False`)
- **Triton Ref:** `torch=2.14.1+cu130 triton=3.8.0`
- **Repo Git SHA:** `161f197503132138d490e1539684c10cb8544c53` (dirty=`0`)
- **CubeCL / CubeK upstream:** `56c1012c571d` / `89e86be8f18d`
- **ncu usable:** `False` (`skipped_by_flag`)
- **Clock lock:** `{'attempted': False, 'locked': False}`
- **Total wall time:** `1676.24s`

## Phase Results

| Phase | Status | Elapsed (s) | Key Metrics |
| --- | --- | ---: | --- |
| `pytest` | **pass** | 346.58 | 158 passed, 7 skipped in 345.33s (0:05:45) |
| `sanitizer` | **pass** | 34.91 | ========= ERROR SUMMARY: 0 errors |
| `composed` | **pass** | 534.89 | median CubeCL/Triton=0.957x |
| `stage3` | **pass** | 45.25 | varied-fused=0.842x |
| `matmul` | **pass** | 265.56 | median CubeCL/Triton=0.893x |
| `conv` | **pass** | 277.62 | median CubeCL/Triton=1.117x |
| `softmax` | **pass** | 147.25 | - |
