# Cloud Qualification Report — NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)

- **Overall Status:** `fail` (execution=`fail`, correctness=`fail`, evidence=`incomplete`)
- **Timestamp (UTC):** `2026-12-31T20:44:02.422415+00:00`
- **Profile:** `standard`
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, 188 SMs, 97249.9 MiB, warp=32)
- **PyTorch / CUDA:** `2.14.1+cu130` / `13.0` (GIL enabled: `False`, Triton in `.venv`: `False`)
- **Triton Ref:** `torch=2.14.1+cu130 triton=3.8.0`
- **Repo Git SHA:** `4a6042a88fafdc210a3b6fd22c12835090930486` (dirty=`0`)
- **CubeCL / CubeK upstream:** `56c1012c571d` / `89e86be8f18d`
- **ncu usable:** `False` (`skipped_by_flag`)
- **Clock lock:** `{'attempted': False, 'locked': False}`
- **Total wall time:** `618.89s`

## Phase Results

| Phase | Status | Exec | Corr | Evid | Elapsed (s) | Key Metrics & Findings |
| --- | --- | --- | --- | --- | ---: | --- |
| `pytest` | **fail** | fail | fail | complete | 311.51 | ============= 3 failed, 155 passed, 7 skipped in 310.69s (0:05:10) ============= |
| `composed` | **fail** | fail | fail | incomplete | 246.82 | selected 0/0; median C/T=0.994x |
| `stage3` | **pass** | pass | pass | partial | 21.72 | plain 20/20; varied-fused=1.055x |
