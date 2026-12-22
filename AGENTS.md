# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

Run Python that imports torch or the backend with `.venv/bin/python` (isolated free-threaded 3.14t, no Triton, pinned PyTorch). The Triton reference runs use `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`.

## Tools and subagents

- A native subagent can be used for review. For Codex it should be gpt 6.2 Sol Medium, for Antigravity it should be Gemini Helium (High).
- Fetch relevant skills when one sounds like it would fit the task at hand.
- Search with `rg`. `.stage0-sources` is gitignored, so pass its path (`rg pattern .stage0-sources/triton`) or use `-uu`; `sources/` is tracked and searched normally.
- gh for Github use is available. Use it to interact with remote upstream repos.

## Folders

- `cubecl_torch` — **the live CubeCL backend**: kernel runtime, descriptor compiler, `torch.compile` front end (`cubecl_torch.inductor`) and custom ops. Build, test and manifest commands are in [`cubecl_torch/README.md`](cubecl_torch/README.md).
- `scoreboard` — real-workload coverage and cost harness (MOSS Image, SDXL, Anima, Krea2, MiniMax, optimizer, etc.); its `cubecl` path uses `cubecl_torch.inductor`.
- `sources` — **CubeCL and CubeK as we develop them**: imported with `git subtree --squash`, our changes as ordinary commits here, upstream revision in `sources/LOCK.toml`, our forks' main (`enferlain/*`) updated with `git subtree push`. We own them: change them as deeply as needed, expect no upstream merges. What we changed and real upstream issues: [`sources/NOTES.md`](sources/NOTES.md).
- `docs` — live architecture (`docs/architecture.md`) and archived research/audit notes (`docs/archive/`).
- `openspec` — specification-driven contracts (`openspec/specs/`) and archived change records (`openspec/changes/archive/`).
- `scripts` — local environment helpers (e.g. `scripts/isolate_python.py` for recreating `.venv`).
- `.stage0-sources` — Read-only reference checkouts of `pytorch`, `tilelang`, `triton`, `burn` and `KohakuMossTrainer` (its `cubecl` and `cubek` checkouts are superseded by `sources/`); see [`.stage0-sources/README.md`](.stage0-sources/README.md) for per-repo summaries, pinned commits and clone dates.
- Historic `stage0`–`stage5`, `fp_hardening`, and pre-consolidation reports are preserved in git history under tag `archive/pre-consolidation-stages`.

## Working rules learned on this repo

Details and commands are in [`cubecl_torch/README.md`](cubecl_torch/README.md) (Running the checks, GPUs on this machine, Comparing with Triton, Inspecting CubeCL kernels).

- **Standard:** Inductor+Triton is the floor for accuracy *and* speed, judged per kernel at matched settings, with no tolerance margins. Noise-level differences are fine. A real gap found inside a task is fixed inside it, unless that would take much more effort; then stop and flag it (a bead) rather than accept it.
- **Take the mechanism, not the result:** before building a piece, find what in existing systems produces the behavior we need for the whole class of cases, not just the case at hand, and decide up front whether to take that mechanism. Look where the problem is actually solved (e.g. Triton's layout and mapping rules), not only where it is nearest. When fixing the same kind of gap a second time, stop and look for the mechanism.
- **CubeK first:** before designing a kernel strategy or plan (reduction layouts, merge orders, vectorization, matmul and attention), check how CubeK and CubeCL (`sources/cubek`, e.g. `crates/cubek-reduce`; `sources/cubecl/crates/cubecl-tile`) already do it. Taking it means taking the code: import it where it fits as is, otherwise copy it into our tree and change whatever our kernels need (numerics, order, hints). Not only imports, and not rebuilding it from its results. Record in the design why it was or wasn't used.
- **Check before claiming:** read the code in `sources/` (CubeCL, CubeK) and `.stage0-sources` (Triton, Inductor, Burn) before asserting how upstream does something, and read both legality layers (Python `inductor/legality.py`, Rust `native/src/plan.rs`) before building on a plan.
- **GPUs:** `cuda:0` is the display RTX 3090 and `cuda:1` the RTX 3080 (the reverse of `nvidia-smi`). Pin devices by name. Time on the 3080 and confirm important results on the 3090 too. Ad-hoc timing needs a clock warm-up.
- **One GPU job at a time.** Never rebuild the native pieces while a GPU job or test run is in flight. Run long jobs in the background and wait for their completion notification; don't poll with `pgrep -f` loops, which match themselves.
- **Style before commits:** ruff format, ruff check, `cargo fmt` and clippy (`-D warnings`) are clean before every commit (commands in Running the checks).
- **Documentation:** when closing a major change, coverage milestone, or source upgrade, check and update the live docs (`docs/architecture.md`, `cubecl_torch/README.md`, `sources/NOTES.md`, `cubecl_torch/testing/coverage_inventory.{py,md}`, and affected canonical specs in `openspec/specs/`), not just the archived change record.
- **Suite:** run with `-n 4`. Clean `/tmp/pytest-of-$USER` and scratch caches after heavy runs.
- **Memories:** lessons and standing decisions live in bd memories. If the `bd prime` output at session start is truncated, read the persisted file it names. Before recommending what to work on next, and after compaction, run `bd memories` and check `work-direction-*`.

## Performance / GPU tooling available

- `ncu` — Nsight Compute; kernel-level profiling, hardware counters, occupancy, memory throughput, stalls, register/shared-memory analysis.
- `nsys` — Nsight Systems; CPU/GPU timeline, CUDA API calls, launch gaps, synchronization, stream activity, NVTX ranges.
- `perf` — Linux CPU sampling/profiling; use for host-side library/function attribution.
- `cProfile` — Python function-level CPU profiling.
- `NVTX` — annotate backend phases/launches so they are identifiable in Nsight traces.
- CUPTI / PyTorch profiler — actual GPU kernel durations, kernel census, CUDA activity tracing.
- CUDA events — warm GPU/event timing; distinguish queue-inclusive timing from intrinsic kernel duration.
- `nvidia-smi` — GPU clocks, utilization, power, temperature and device-state checks.
- `nvdisasm` — inspect generated SASS.
- `cuobjdump` — inspect CUDA binaries/fatbins, PTX/SASS and resource information.
- `ptxas` — offline PTX assembly/resource diagnostics.
- CUDA Driver API attributes — production kernel register/local/shared-memory and launch-resource queries.
- Compute Sanitizer — CUDA memory, race, initialization and synchronization correctness checks.

Linux-native Nsight tools should be preferred for WSL processes. Windows CUDA 13.1 `ptxas`, `nvdisasm`, and `cuobjdump` are also available through WSL interop for offline diagnostics; production compilation remains CUDA 13.0 NVRTC.

## Disk space

Space is finite (WSL's virtual disk only grows on the Windows drive). Anything that writes
large temporary output (per-case caches, traces, profiles, captured tensors) must delete it
when done unless the caller asked to keep it: harness work directories, scratch inputs,
`.ncu-rep`/`.nsys-rep` files. The corpus manifest harness uses ~8 GB of caches per
run and remove them unless `--work` is given. After heavy runs, check `du -sh /tmp` and the
repo's ignored caches, and clean up what is no longer needed.

<!-- codebase-memory-mcp:start -->
## Codebase Memory

This repository uses Codebase Memory for structural code exploration.
Use the installed `codebase-memory` skill for architecture, symbol discovery,
call/dependency tracing, impact analysis, and related structural queries.
Prefer its graph workflow before broad grep/glob/file exploration.
<!-- codebase-memory-mcp:end -->

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:6cd5cc61 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/SYNC_CONCEPTS.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
