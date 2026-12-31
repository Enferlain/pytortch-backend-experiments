# Cloud Qualification Report — NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)

- **Timestamp (UTC):** `2026-12-31T17:10:16.485733+00:00`
- **Profile:** `standard`
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, 188 SMs, 97249.9 MiB, warp=32)
- **PyTorch / CUDA:** `2.14.1+cu130` / `13.0` (GIL enabled: `False`, Triton in `.venv`: `False`)
- **Triton Ref:** `torch=2.14.1+cu130 triton=3.8.0`
- **Repo Git SHA:** `161f197503132138d490e1539684c10cb8544c53` (dirty=`0`)
- **CubeCL / CubeK upstream:** `56c1012c571d` / `89e86be8f18d`
- **ncu usable:** `False` (`skipped_by_flag`)
- **Clock lock:** `{'attempted': False, 'locked': False}`
- **Total wall time:** `2693.58s`

## Phase Results

| Phase | Status | Elapsed (s) | Key Metrics |
| --- | --- | ---: | --- |
| `pytest` | **fail** | 1800.09 | [cloud_qualify] TIMEOUT after 1800s: /workspace/.venv/bin/python -m pytest -q -n 4 --tb=short cubecl_torch/testing/test_runtime_trace_gil.py cubecl_torch/testing/test_bridge.py cubecl_torch/testing/test_cubek_bridged.py cubecl_torch/testing/test_composed_reduce_bridge.py cubecl_torch/testing/test_welford_compose.py cubecl_torch/testing/test_online_softmax.py cubecl_torch/testing/test_scan.py cubecl_torch/testing/test_sort.py cubecl_torch/testing/test_cuda_graph_capture.py cubecl_torch/testing/test_bridge_matmul.py cubecl_torch/testing/test_matmul_templates.py cubecl_torch/testing/test_bridge_conv.py cubecl_torch/testing/test_conv_templates.py cubecl_torch/testing/test_contracts_effects.py |
| `sanitizer` | **pass** | 20.49 | ========= ERROR SUMMARY: 0 errors |
| `composed` | **pass** | 249.14 | median CubeCL/Triton=1.048x |
| `stage3` | **pass** | 20.54 | varied-fused=1.055x |
| `matmul` | **pass** | 168.56 | median CubeCL/Triton=1.221x |
| `conv` | **pass** | 336.56 | median CubeCL/Triton=1.053x |
| `softmax` | **pass** | 77.52 | - |
