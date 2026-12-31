# Cloud Qualification Report — NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)

- **Overall Status:** `fail` (execution=`pass`, correctness=`fail`, evidence=`partial`)
- **Timestamp (UTC):** `2026-12-31T22:17:36.332400+00:00`
- **Profile:** `standard`
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, 188 SMs, 97249.9 MiB, warp=32)
- **PyTorch / CUDA:** `2.14.1+cu130` / `13.0` (GIL enabled: `False`, Triton in `.venv`: `False`)
- **Triton Ref:** `torch=2.14.1+cu130 triton=3.8.0`
- **Repo Git SHA:** `3b7445687216bafcaa7f030584e1ad97d34111af` (dirty=`0`)
- **CubeCL / CubeK upstream:** `56c1012c571d` / `89e86be8f18d`
- **ncu usable:** `False` (`skipped_by_flag`)
- **Clock lock:** `{'attempted': False, 'locked': False}`
- **Total wall time:** `494.0s`

## Phase Results

| Phase | Status | Exec | Corr | Evid | Elapsed (s) | Key Metrics & Findings |
| --- | --- | --- | --- | --- | ---: | --- |
| `pytest` | **pass** | pass | pass | complete | 173.87 | ================== 158 passed, 7 skipped in 172.86s (0:02:52) ================== |
| `composed` | **fail** | pass | fail | partial | 278.0 | selected 27/30; fp64 29/30; large10 3/4; forced_cand_fails=74; nonfinite 5/5; dyn=failed; median C/T=1.004x |
