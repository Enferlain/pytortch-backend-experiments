"""Stage 3 qualification harness for CubeK tile-stack reductions.

Qualifies EVERY distinct prepared ``ReduceCandidate`` (deduplicated strictly by
``prepared_group``) for both plain ``cubek_reduce`` row sums and fused
``cubek_fused_reduce`` RMSNorm weight gradients, with:

- Explicit status taxonomy: ``pass``, ``not_applicable``, ``compile_failed``,
  ``numerical_failed``, ``missing_measurement`` (and ``perf_deficit`` in timing).
- Independent per-stage candidate pinning for Inductor split reductions so
  partial and final stages are never forced to share a candidate.
- Evaluation of CubeK's own zero-tuning selection rule (``cubek_selected`` from
  ``select.rs``) alongside all distinct prepared candidates.
- Separate measurement of:
  1. Kernel-only GPU time & hardware counters (``ncu`` fixed clocks),
  2. Complete device execution time (CUPTI activity sum including workspace
     memsets, extra launches, and multi-stage execution),
  3. Warm host dispatch latency & cold first-call compile time.
"""

import argparse
import csv
import io
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

from cubecl_torch.testing.harnesses.extrema_timing import (
    PYTHON,
    REPO,
    resolve_cuda_device,
    resolve_device_name,
)

# Plain row-sum band cases covering short, odd, few-row, medium, and long rows
# across float32, float16, and bfloat16 (normal and offset data).
PLAIN_REPRESENTATIVE_CASES = [
    "row_sum-float32-64x31-normal",
    "row_sum-float32-64x31-offset",
    "row_sum-float32-7x2049-normal",
    "row_sum-float32-7x2049-offset",
    "row_sum-float32-300x4096-normal",
    "row_sum-float32-300x4096-offset",
    "row_sum-float32-2048x4099-normal",
    "row_sum-float32-2048x4099-offset",
    "row_sum-float32-2048x8192-normal",
    "row_sum-float32-2048x8192-offset",
    "row_sum-float32-256x32768-normal",
    "row_sum-float32-256x32768-offset",
    "row_sum-bfloat16-64x31-normal",
    "row_sum-bfloat16-7x2049-normal",
    "row_sum-bfloat16-300x4096-normal",
    "row_sum-bfloat16-2048x4099-normal",
    "row_sum-bfloat16-2048x8192-normal",
    "row_sum-bfloat16-2048x8192-offset",
    "row_sum-float16-300x4096-normal",
    "row_sum-float16-2048x8192-normal",
]

TIMING_PLAIN_CASES = [
    ("float32", (64, 31)),
    ("float32", (7, 2049)),
    ("float32", (300, 4096)),
    ("float32", (2048, 4099)),
    ("float32", (2048, 8192)),
    ("float32", (256, 32768)),
    ("bfloat16", (300, 4096)),
    ("bfloat16", (2048, 8192)),
]

# Routine-family and selection-boundary cases exercising UnitDirect,
# PlaneShuffle, CubeStaged (planes=4/8/16 and Inductor split stages), and
# live HypercubeLastArrival (split_reductions=False so Inductor does not
# pre-split the row below MIN_HYPERCUBE_EXTENT=32768).
# Each entry is (dtype, shape, split_reductions).
TIMING_FAMILY_CASES = [
    # UnitDirect (many rows, short cols)
    ("float32", (131072, 32), True),
    ("float32", (8192, 64), True),
    ("bfloat16", (131072, 32), True),
    # PlaneShuffle (thousands of rows, short/medium cols)
    ("float32", (4096, 128), True),
    ("float32", (4096, 256), True),
    ("float32", (16384, 31), True),
    ("bfloat16", (4096, 256), True),
    # CubeStaged plane boundaries & Inductor split stages
    ("float32", (64, 63), True),
    ("float32", (64, 64), True),
    ("float32", (300, 2047), True),
    ("float32", (300, 2048), True),
    ("float32", (1, 8192), True),
    ("float32", (4, 16384), True),
    ("float32", (4, 32768), True),
    ("float32", (1, 131072), True),
    ("bfloat16", (4, 32768), True),
    # Live HypercubeLastArrival (unsplit long rows >= 32768)
    ("float32", (1, 32768), False),
    ("float32", (1, 65536), False),
    ("float32", (4, 65536), False),
    ("float32", (1, 131072), False),
    ("bfloat16", (1, 65536), False),
    ("bfloat16", (4, 65536), False),
]


def _gpu_index(torch, gpu):
    return resolve_cuda_device(torch, gpu)


def distinct_prepared(info, *, include_atomic=False):
    """Deduplicates ``info['candidates']`` strictly by ``prepared_group``.

    Returns ``(distinct_applicable, declined, atomics)``.
    """
    seen = {}
    distinct = []
    declined = []
    atomics = []
    for entry in info["candidates"]:
        if not entry["applicable"]:
            declined.append(entry)
        elif entry.get("is_atomic", False) and not include_atomic:
            atomics.append(entry)
        else:
            group = entry["prepared_group"]
            if group not in seen:
                seen[group] = entry["name"]
                distinct.append(entry)
    return distinct, declined, atomics


def pin_per_stage(strategy, stage_map):
    """Pins different opaque CubeK candidates on different reduction stages
    encountered in a single ``torch.compile`` graph.

    ``stage_map`` maps stage index (``0``, ``1``, ...) -> opaque candidate name
    (or ``"__cubek_rule__"`` to use CubeK's own ``select.rs`` pick for that
    stage, or ``None`` / ``"__native_only__"`` to explicitly withdraw CubeK
    candidates and use legacy native plans for that stage).
    """
    from cubecl_torch.compiler.plan import CUBEK_REDUCE, FUSED_REDUCE, PhysicalCandidate
    from cubecl_torch.inductor import legality, tuning
    from cubecl_torch.runtime import bridge

    orig_candidates = tuning.candidates
    stage_counter = {"n": 0}
    chosen_log = []

    def forced(semantic, scalars, tensors, target, **kwargs):
        if semantic.get("schema") != 3:
            return orig_candidates(semantic, scalars, tensors, target, **kwargs)

        # When withdrawing CubeK globally (__native_only__), strip CubeK before
        # legality supersedes legacy native plans on EVERY schema 3 reduction
        # (including 1-row and split stages that route through FUSED_REDUCE).
        if stage_map.get("*") == "__native_only__":
            idx = stage_counter["n"]
            stage_counter["n"] += 1
            orig_cubek = legality.cubek_candidates
            legality.cubek_candidates = lambda *a, **kw: ([], [])
            try:
                accepted, rejected = orig_candidates(
                    semantic, scalars, tensors, target, **kwargs
                )
            finally:
                legality.cubek_candidates = orig_cubek
            chosen_log.append(
                {
                    "stage": idx,
                    "pin": "__native_only__",
                    "status": "native",
                    "native_plans": [p.strategy for p in accepted],
                }
            )
            return accepted, rejected

        # Peek at whether this reduction stage is eligible for the requested
        # strategy before advancing the stage counter. For plain row sums,
        # 1-row reductions route through FUSED_REDUCE in legality, so allow
        # FUSED_REDUCE fallback when CUBEK_REDUCE declines.
        eff_strategy = strategy
        if strategy == CUBEK_REDUCE:
            eligible = legality.cubek_reason(semantic, scalars, tensors) is None
            agreed = None
            if not eligible:
                agreed, why = legality.fused_operand(semantic, kwargs.get("layouts"))
                if why is None:
                    eligible = True
                    eff_strategy = FUSED_REDUCE
        elif strategy == FUSED_REDUCE:
            agreed, why = legality.fused_operand(semantic, kwargs.get("layouts"))
            eligible = why is None
        else:
            raise ValueError(f"unknown strategy {strategy}")

        if not eligible:
            return orig_candidates(semantic, scalars, tensors, target, **kwargs)

        idx = stage_counter["n"]
        stage_counter["n"] += 1
        target_name = stage_map.get(idx, stage_map.get("*"))
        if target_name in (None, "__native_only__"):
            # Explicitly withdraw CubeK admission before legality supersedes
            # legacy native plans so native_default runs genuine native code.
            orig_cubek = legality.cubek_candidates
            legality.cubek_candidates = lambda *a, **kw: ([], [])
            try:
                accepted, rejected = orig_candidates(
                    semantic, scalars, tensors, target, **kwargs
                )
            finally:
                legality.cubek_candidates = orig_cubek
            chosen_log.append(
                {
                    "stage": idx,
                    "pin": "__native_only__",
                    "status": "native",
                    "native_plans": [p.strategy for p in accepted],
                }
            )
            return accepted, rejected

        accepted, rejected = orig_candidates(
            semantic, scalars, tensors, target, **kwargs
        )

        device = legality._cubek_device(tensors, target)
        if eff_strategy == CUBEK_REDUCE:
            from cubecl_torch.compiler.indexing import evaluate

            rows = evaluate(semantic["outer"], scalars)
            cols = evaluate(semantic["reduction_extent"], scalars)
            load_dtype = next(legality.memory_ops(semantic["ops"], "load"))["dtype"]
            store_dtype = next(legality.memory_ops(semantic["ops"], "store"))["dtype"]
            info = bridge.reduce_candidates(
                device,
                (rows, cols),
                (cols, 1),
                (rows, 1),
                (1, 1),
                1,
                load_dtype,
                "float32",
                store_dtype,
                has_epilogue=False,
            )
        else:
            info = bridge.fused_reduce_candidates(device, semantic, agreed)

        if target_name == "__cubek_rule__":
            target_name = info.get("cubek_selected")
            if target_name is None:
                chosen_log.append(
                    {"stage": idx, "pin": "__cubek_rule__", "status": "not_applicable"}
                )
                return accepted, rejected

        entry = next((c for c in info["candidates"] if c["name"] == target_name), None)
        if entry is None or not entry["applicable"] or entry["is_atomic"]:
            reason = (
                "unknown candidate"
                if entry is None
                else legality.ATOMIC_HOLD_OUT_REASON
                if entry["is_atomic"]
                else entry.get("decline_reason") or "not applicable"
            )
            chosen_log.append(
                {
                    "stage": idx,
                    "pin": target_name,
                    "status": "not_applicable",
                    "reason": reason,
                }
            )
            return accepted, rejected

        plan = PhysicalCandidate(eff_strategy, candidate=target_name)
        chosen_log.append(
            {
                "stage": idx,
                "pin": target_name,
                "status": "pinned",
                "prepared_group": entry["prepared_group"],
                "requires_workspace": entry["requires_workspace"],
                "cube_count": entry["cube_count"],
                "cube_dim": entry["cube_dim"],
                "cubek_selected": info.get("cubek_selected"),
            }
        )
        return [plan], [r for r in rejected if r["plan"] != plan.to_dict()]

    tuning.candidates = forced
    return orig_candidates, stage_counter, chosen_log


def cmd_band_plain(gpu, case_names, out_path, *, all_cases_flag=False, rule_only=False):
    """Runs Triton-band qualification across ALL distinct prepared candidates
    (or only CubeK's ``select.rs`` rule when ``rule_only=True``) for plain
    ``row_sum`` cases."""
    from cubecl_torch.runtime import bridge, guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci
    from cubecl_torch.compiler.plan import CUBEK_REDUCE

    ci.install()
    from cubecl_torch.inductor import tuning
    from cubecl_torch.testing.harnesses import welford_band
    from cubecl_torch.testing.harnesses import welford_reference as ref

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)
    all_cases = {c["name"]: c for c in ref.cases() if c["kind"] == "row_sum"}
    if case_names:
        names = case_names
    elif all_cases_flag:
        names = list(all_cases)
    else:
        names = [n for n in PLAIN_REPRESENTATIVE_CASES if n in all_cases]
    report = {
        "gpu": gpu,
        "device": torch.cuda.get_device_name(dev),
        "kind": "plain_row_sum",
        "rule_only": rule_only,
        "cases": {},
    }

    for name in names:
        case = all_cases.get(name)
        if case is None:
            report["cases"][name] = {
                "status": "missing_measurement",
                "reason": "unknown case",
            }
            continue
        rows, cols = case["shape"]
        dtype = str(case["dtype"]).removeprefix("torch.")
        info = bridge.reduce_candidates(
            dev,
            (rows, cols),
            (cols, 1),
            (rows, 1),
            (1, 1),
            1,
            dtype,
            "float32",
            dtype,
            has_epilogue=False,
        )
        distinct, declined, atomics = distinct_prepared(info)
        if rule_only:
            sel = info.get("cubek_selected")
            to_eval = [e for e in distinct if e["name"] == sel]
            if not to_eval and sel is not None:
                match = next((c for c in info["candidates"] if c["name"] == sel), None)
                if match is not None:
                    to_eval = [match]
        else:
            to_eval = distinct
        case_out = {
            "shape": [rows, cols],
            "dtype": dtype,
            "data": case["data"],
            "cubek_selected": info.get("cubek_selected"),
            "workspace_bytes": info["workspace_bytes"],
            "distinct_count": len(distinct),
            "declined_count": len(declined),
            "atomic_count": len(atomics),
            "candidates": {},
        }
        for entry in to_eval:
            cname = entry["name"]
            before_launches = bridge.launch_count()
            orig, _counter, log = pin_per_stage(CUBEK_REDUCE, {0: cname})
            try:
                measured = welford_band.measure({name}, ref, None)
            except Exception as err:  # noqa: BLE001
                case_out["candidates"][cname] = {
                    "status": "compile_failed",
                    "error": str(err)[:300],
                    "prepared_group": entry["prepared_group"],
                    "requires_workspace": entry["requires_workspace"],
                    "cube_count": entry["cube_count"],
                    "cube_dim": entry["cube_dim"],
                }
                continue
            finally:
                tuning.candidates = orig
            bridge_launches = bridge.launch_count() - before_launches
            row = measured.get(name)
            if row is None:
                status = "missing_measurement"
                rec = {"status": status}
            elif "error" in row:
                rec = {"status": "compile_failed", "error": row["error"]}
            elif not log or log[0]["status"] != "pinned":
                rec = {
                    "status": "not_applicable",
                    "reason": log[0].get("reason") if log else "not pinned",
                }
            elif bridge_launches <= 0:
                rec = {
                    "status": "execution_mismatch",
                    "reason": f"expected bridge launches > 0, got {bridge_launches}",
                }
            else:
                triton_mean = statistics.mean(row["errors"]["triton"]["sum"])
                cubecl_mean = statistics.mean(row["errors"]["cubecl"]["sum"])
                ratio = (
                    cubecl_mean / triton_mean
                    if triton_mean
                    else (1.0 if cubecl_mean == 0 else float("inf"))
                )
                st = row["sign_test"]["sum"]
                rec = {
                    "status": "numerical_failed" if row["outside"] else "pass",
                    "outside": row["outside"],
                    "mean_ratio": round(ratio, 4),
                    "cubecl_mean": cubecl_mean,
                    "triton_mean": triton_mean,
                    "p": st["p"],
                    "p_mean": st["p_mean"],
                    "wins": st["wins"],
                    "losses": st["losses"],
                    "ties": st["ties"],
                    "nonfinite": st["nonfinite"],
                    "bridge_launches": bridge_launches,
                }
            rec.update(
                {
                    "prepared_group": entry["prepared_group"],
                    "requires_workspace": entry["requires_workspace"],
                    "cube_count": entry["cube_count"],
                    "cube_dim": entry["cube_dim"],
                    "is_cubek_selected": cname == info.get("cubek_selected"),
                }
            )
            case_out["candidates"][cname] = rec
        report["cases"][name] = case_out
        n_pass = sum(
            1 for r in case_out["candidates"].values() if r["status"] == "pass"
        )
        sel = case_out["cubek_selected"]
        sel_r = case_out["candidates"].get(sel, {})
        print(
            f"[plain {gpu}] {name}: {n_pass}/{len(to_eval)} pass | "
            f"cubek_selected={sel!r} -> {sel_r.get('status')} (ratio={sel_r.get('mean_ratio')})",
            flush=True,
        )

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _capture_fused_stages(dev, case):
    """Captures the Inductor reduction stages (semantic, layouts, agreed layout,
    CubeK candidate info) for a fused ``weight_gradient`` case."""
    import torch

    import cubecl_torch.inductor as ci
    from cubecl_torch.inductor import legality, tuning
    from cubecl_torch.runtime import bridge
    from cubecl_torch.testing.harnesses import fused_reduction_reference as ref

    captured = []
    orig_init = tuning.AutotunedKernel.__init__

    def record(self, semantic, *args, **kwargs):
        orig_init(self, semantic, *args, **kwargs)
        if semantic.get("schema") == 3:
            agreed, why = legality.fused_operand(semantic, self.layouts)
            captured.append((semantic, self.layouts, agreed, why))

    torch._dynamo.reset()
    tuning.CACHE.clear()
    tuning.AutotunedKernel.__init__ = record
    try:
        args = [a.cuda(dev) for a in ref.case_inputs(case)[0]]
        compiled = torch.compile(
            ref.FUNCTIONS[case["kind"]], backend=ci.compile_backend, dynamic=False
        )
        compiled(*args)
        torch.cuda.synchronize(dev)
    finally:
        tuning.AutotunedKernel.__init__ = orig_init

    stages = []
    for idx, (semantic, _layouts, agreed, why) in enumerate(captured):
        info = (
            bridge.fused_reduce_candidates(dev, semantic, agreed)
            if why is None
            else None
        )
        stages.append(
            {
                "stage": idx,
                "outer": semantic["outer"].get("value"),
                "extent": semantic["reduction_extent"].get("value"),
                "agreed_layout": agreed,
                "semantic_refusal": why,
                "info": info,
            }
        )
    return stages


def cmd_band_fused(gpu, case_names, out_path):
    """Runs Triton-band qualification across ALL distinct prepared candidates
    per stage (independent per-stage pinning!) plus CubeK's ``select.rs`` rule
    for RMSNorm ``weight_gradient`` cases."""
    from cubecl_torch.runtime import guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci
    from cubecl_torch.compiler.plan import FUSED_REDUCE

    ci.install()
    from cubecl_torch.inductor import tuning
    from cubecl_torch.testing.harnesses import fused_reduction_reference as ref
    from cubecl_torch.testing.harnesses import welford_band

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)
    data_path = ref.DATA[gpu]
    all_cases = {c["name"]: c for c in ref.cases()}
    names = case_names or list(all_cases)
    report = {
        "gpu": gpu,
        "device": torch.cuda.get_device_name(dev),
        "kind": "fused_weight_gradient",
        "cases": {},
    }

    for name in names:
        case = all_cases.get(name)
        if case is None:
            report["cases"][name] = {
                "status": "missing_measurement",
                "reason": "unknown case",
            }
            continue
        stages = _capture_fused_stages(dev, case)
        case_out = {
            "shape": list(case["shape"]),
            "dtype": str(case["dtype"]).removeprefix("torch."),
            "stage_count": len(stages),
            "stages": [],
            "cubek_rule_end_to_end": None,
        }

        def eval_map(stage_map, case_name=name):
            orig, _counter, log = pin_per_stage(FUSED_REDUCE, stage_map)
            try:
                measured = welford_band.measure({case_name}, ref, data_path)
            except Exception as err:  # noqa: BLE001
                return {
                    "status": "compile_failed",
                    "error": str(err)[:300],
                    "stages": log,
                }
            finally:
                tuning.candidates = orig
            row = measured.get(case_name)
            if row is None:
                return {"status": "missing_measurement", "stages": log}
            if "error" in row:
                return {
                    "status": "compile_failed",
                    "error": row["error"],
                    "stages": log,
                }
            triton_mean = statistics.mean(row["errors"]["triton"]["sum"])
            cubecl_mean = statistics.mean(row["errors"]["cubecl"]["sum"])
            ratio = (
                cubecl_mean / triton_mean
                if triton_mean
                else (1.0 if cubecl_mean == 0 else float("inf"))
            )
            st = row["sign_test"]["sum"]
            return {
                "status": "numerical_failed" if row["outside"] else "pass",
                "outside": row["outside"],
                "mean_ratio": round(ratio, 4),
                "cubecl_mean": cubecl_mean,
                "triton_mean": triton_mean,
                "p": st["p"],
                "p_mean": st["p_mean"],
                "wins": st["wins"],
                "losses": st["losses"],
                "ties": st["ties"],
                "nonfinite": st["nonfinite"],
                "stages": log,
            }

        # Evaluate CubeK's own zero-tuning rule independently on every stage!
        rule_map = {s["stage"]: "__cubek_rule__" for s in stages}
        case_out["cubek_rule_end_to_end"] = eval_map(rule_map)

        # Evaluate every distinct prepared candidate on each stage independently
        # (other stages use qualified native baseline so stage errors are isolated).
        for stg in stages:
            idx = stg["stage"]
            info = stg["info"]
            if info is None:
                case_out["stages"].append(
                    {
                        "stage": idx,
                        "outer": stg["outer"],
                        "extent": stg["extent"],
                        "status": "not_applicable",
                        "reason": stg["semantic_refusal"],
                    }
                )
                continue
            distinct, declined, atomics = distinct_prepared(info)
            stg_rec = {
                "stage": idx,
                "outer": stg["outer"],
                "extent": stg["extent"],
                "agreed_layout": stg["agreed_layout"],
                "cubek_selected": info.get("cubek_selected"),
                "workspace_bytes": info["workspace_bytes"],
                "distinct_count": len(distinct),
                "declined_count": len(declined),
                "atomic_count": len(atomics),
                "candidates": {},
            }
            for entry in distinct:
                cname = entry["name"]
                stage_map = {
                    s["stage"]: (cname if s["stage"] == idx else None) for s in stages
                }
                res = eval_map(stage_map)
                res.update(
                    {
                        "prepared_group": entry["prepared_group"],
                        "requires_workspace": entry["requires_workspace"],
                        "cube_count": entry["cube_count"],
                        "cube_dim": entry["cube_dim"],
                        "is_cubek_selected": cname == info.get("cubek_selected"),
                    }
                )
                stg_rec["candidates"][cname] = res
            case_out["stages"].append(stg_rec)
            n_pass = sum(
                1 for r in stg_rec["candidates"].values() if r["status"] == "pass"
            )
            sel = stg_rec["cubek_selected"]
            sel_r = stg_rec["candidates"].get(sel, {})
            print(
                f"[fused {gpu}] {name} stage {idx} ({stg['outer']}x{stg['extent']}): "
                f"{n_pass}/{len(distinct)} pass | cubek_selected={sel!r} -> "
                f"{sel_r.get('status')} (ratio={sel_r.get('mean_ratio')})",
                flush=True,
            )

        e2e = case_out["cubek_rule_end_to_end"]
        print(
            f"[fused {gpu}] {name} END-TO-END cubek_rule -> {e2e['status']} "
            f"(ratio={e2e.get('mean_ratio')})",
            flush=True,
        )
        report["cases"][name] = case_out

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _expected_impl(backend, stage_map):
    if backend == "triton":
        return "triton"
    if stage_map is None:
        return "cubek"
    vals = list(stage_map.values())
    if vals and all(v in (None, "__native_only__") for v in vals):
        return "native"
    return "cubek"


def _verify_execution(expected, bridge_launches, kernel_names, chosen_log=None):
    """Verifies that the executed CUDA path matches the requested implementation."""
    if expected == "native":
        if bridge_launches != 0:
            return (
                False,
                f"expected native_default (0 bridge launches), observed {bridge_launches}",
            )
        if not kernel_names:
            return False, "expected >= 1 CUDA kernel launch for native_default"
        return True, None
    if expected == "cubek":
        if bridge_launches <= 0:
            return (
                False,
                f"expected CubeK bridge execution (>0 bridge launches), observed {bridge_launches}",
            )
        if chosen_log and any(s.get("status") != "pinned" for s in chosen_log):
            return False, f"stage pinning failed: {chosen_log}"
        return True, None
    if expected == "triton":
        if not kernel_names:
            return False, "expected >= 1 CUDA kernel launch for triton"
        if not any("triton" in n.lower() for n in kernel_names):
            return (
                False,
                f"expected triton kernel in CUDA events, observed {kernel_names}",
            )
        return True, None
    return True, None


def _run_ncu_worker(gpu, mode, backend, spec_json):
    """Worker invoked under ``ncu --nvtx --nvtx-include target/``."""
    spec = json.loads(spec_json)
    chosen_log = []
    bridge_mod = None

    if backend == "cubecl":
        from cubecl_torch.runtime import bridge, guard

        guard.install()
        bridge_mod = bridge
        import torch

        import cubecl_torch.inductor as ci
        from cubecl_torch.compiler.plan import CUBEK_REDUCE, FUSED_REDUCE

        ci.install()
        compile_backend = ci.compile_backend
        if spec.get("stage_map") is not None:
            strat = CUBEK_REDUCE if mode in ("plain", "families") else FUSED_REDUCE
            stage_map = {
                (int(k) if k != "*" else "*"): v for k, v in spec["stage_map"].items()
            }
            _, _, chosen_log = pin_per_stage(strat, stage_map)
    else:
        import torch

        compile_backend = "inductor"

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    dtype = getattr(torch, spec["dtype"])
    shape = tuple(spec["shape"])
    if mode in ("plain", "families"):
        x = torch.randn(shape, device="cuda", dtype=dtype)
        fn = lambda t: t.sum(-1)  # noqa: E731
        args = (x,)
    else:
        from cubecl_torch.testing.harnesses.fused_reduction_timing import (
            weight_gradient,
        )

        g = torch.randn(shape, device="cuda", dtype=dtype)
        x = torch.randn(shape, device="cuda", dtype=dtype)
        rstd = torch.rand(shape[0], device="cuda", dtype=dtype) + 0.5
        fn = weight_gradient
        args = (g, x, rstd)

    torch._dynamo.reset()
    torch._inductor.config.split_reductions = bool(spec.get("split_reductions", True))
    f = torch.compile(fn, backend=compile_backend, dynamic=False)
    for _ in range(5):
        f(*args)
    torch.cuda.synchronize()
    before = bridge_mod.launch_count() if bridge_mod is not None else 0
    torch.cuda.nvtx.range_push("target")
    torch.cuda.nvtx.range_push(spec["label"])
    f(*args)
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    after = bridge_mod.launch_count() if bridge_mod is not None else 0
    print(
        "__EXEC_META__:"
        + json.dumps(
            {
                "bridge_launches": after - before,
                "chosen_stages": chosen_log,
            }
        ),
        flush=True,
    )


def _run_ncu_worker_batch(gpu, mode, spec_json):
    """Batched CubeCL worker invoked under ``ncu --nvtx --nvtx-include target/``
    measuring many pinned candidate configs in one process."""
    spec = json.loads(spec_json)
    from cubecl_torch.runtime import bridge, guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci
    from cubecl_torch.compiler.plan import CUBEK_REDUCE, FUSED_REDUCE

    ci.install()
    from cubecl_torch.inductor import tuning

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    dtype = getattr(torch, spec["dtype"])
    shape = tuple(spec["shape"])
    if mode in ("plain", "families"):
        x = torch.randn(shape, device="cuda", dtype=dtype)
        fn = lambda t: t.sum(-1)  # noqa: E731
        args = (x,)
    else:
        from cubecl_torch.testing.harnesses.fused_reduction_timing import (
            weight_gradient,
        )

        g = torch.randn(shape, device="cuda", dtype=dtype)
        x = torch.randn(shape, device="cuda", dtype=dtype)
        rstd = torch.rand(shape[0], device="cuda", dtype=dtype) + 0.5
        fn = weight_gradient
        args = (g, x, rstd)

    strat = CUBEK_REDUCE if mode in ("plain", "families") else FUSED_REDUCE
    meta = {}
    for idx, item in enumerate(spec["configs"]):
        smap = {(int(k) if k != "*" else "*"): v for k, v in item["stage_map"].items()}
        tuning.CACHE.clear()
        torch._dynamo.reset()
        orig, _, chosen_log = pin_per_stage(strat, smap)
        try:
            f = torch.compile(fn, backend=ci.compile_backend, dynamic=False)
            for _ in range(3):
                f(*args)
            torch.cuda.synchronize()
            before = bridge.launch_count()
            torch.cuda.nvtx.range_push("target")
            torch.cuda.nvtx.range_push(f"cfg_{idx}")
            f(*args)
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            meta[f"cfg_{idx}"] = {
                "bridge_launches": bridge.launch_count() - before,
                "chosen_stages": chosen_log,
            }
        finally:
            tuning.candidates = orig
    print("__EXEC_META__:" + json.dumps(meta), flush=True)


def _parse_ncu_launch(r):
    us = float(r["gpu__time_duration.sum"].replace(",", "")) / 1e3
    return {
        "us": round(us, 3),
        "grid": int(r["launch__grid_size"].replace(",", "")),
        "block": int(r["launch__block_size"].replace(",", "")),
        "regs": int(float(r["launch__registers_per_thread"].replace(",", ""))),
        "dram_pct": round(
            float(
                r["dram__throughput.avg.pct_of_peak_sustained_elapsed"].replace(",", "")
            ),
            1,
        ),
        "warps_pct": round(
            float(
                r["sm__warps_active.avg.pct_of_peak_sustained_active"].replace(",", "")
            ),
            1,
        ),
    }


def _measure_ncu_batch(gpu, mode, base_spec, configs):
    """Measures many CubeCL candidate configs under a single ``ncu`` run."""
    payload = {
        **base_spec,
        "configs": [{"name": name, "stage_map": smap} for name, smap in configs],
    }
    with tempfile.TemporaryDirectory() as scratch:
        log = Path(scratch) / "ncu.csv"
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(REPO)
        proc = subprocess.run(
            [
                "ncu",
                "--nvtx",
                "--nvtx-include",
                "target/",
                "--print-nvtx-rename",
                "kernel",
                "--metrics",
                ",".join(NCU_METRICS),
                "--csv",
                "--page",
                "raw",
                "--log-file",
                str(log),
                PYTHON["cubecl"],
                "-m",
                "cubecl_torch.testing.harnesses.stage3_qualify",
                "_ncu_worker_batch",
                gpu,
                mode,
                json.dumps(payload),
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[-400:]
            return {
                name: {"status": "compile_failed", "error": err} for name, _ in configs
            }
        text = log.read_text()
        if '"ID"' not in text:
            return {
                name: {"status": "missing_measurement", "error": "no ncu CSV rows"}
                for name, _ in configs
            }
        rows = list(csv.DictReader(io.StringIO(text[text.index('"ID"') :])))
        by_tag = {f"cfg_{i}": [] for i in range(len(configs))}
        for r in rows[1:]:
            tag = r.get("Kernel Name", "").split("/", 1)[0]
            if tag in by_tag:
                by_tag[tag].append(_parse_ncu_launch(r))
        exec_meta = {}
        for line in (proc.stdout or "").splitlines():
            if line.startswith("__EXEC_META__:"):
                exec_meta = json.loads(line.split(":", 1)[1])
        out = {}
        for i, (name, smap) in enumerate(configs):
            tag = f"cfg_{i}"
            launches = by_tag[tag]
            m = exec_meta.get(tag, {})
            if not launches:
                out[name] = {
                    "status": "missing_measurement",
                    "error": "no ncu rows for cfg",
                }
            else:
                expected = _expected_impl("cubecl", smap)
                ok, err = _verify_execution(
                    expected,
                    m.get("bridge_launches", 0),
                    [tag],
                    m.get("chosen_stages"),
                )
                out[name] = {
                    "status": "ok" if ok else "execution_mismatch",
                    **({"error": err} if not ok else {}),
                    "kernel_only_us": round(sum(x["us"] for x in launches), 3),
                    "launches": launches,
                    "bridge_launches": m.get("bridge_launches"),
                    "chosen_stages": m.get("chosen_stages"),
                }
        return out


def _measure_complete_batch(gpu, mode, base_spec, configs, repeats=40):
    """Measures complete device (CUPTI incl. memsets) and warm host time for
    many pinned CubeCL configs in one warm process."""
    payload = {
        **base_spec,
        "configs": [{"name": name, "stage_map": smap} for name, smap in configs],
    }
    script = r"""
import json, statistics, sys, time
gpu, mode, payload_json, repeats = sys.argv[1:]
repeats = int(repeats)
payload = json.loads(payload_json)
from cubecl_torch.runtime import bridge, guard
guard.install()
import torch
from cubecl_torch.compiler.plan import CUBEK_REDUCE, FUSED_REDUCE
import cubecl_torch.inductor as ci
ci.install()
from cubecl_torch.inductor import tuning
from cubecl_torch.testing.harnesses.extrema_timing import resolve_cuda_device
from cubecl_torch.testing.harnesses.stage3_qualify import _expected_impl, _verify_execution, pin_per_stage

dev = resolve_cuda_device(torch, gpu)
torch.cuda.set_device(dev)

dtype = getattr(torch, payload["dtype"])
shape = tuple(payload["shape"])
if mode in ("plain", "families"):
    x = torch.randn(shape, device="cuda", dtype=dtype)
    fn = lambda t: t.sum(-1)
    args = (x,)
else:
    from cubecl_torch.testing.harnesses.fused_reduction_timing import weight_gradient
    g = torch.randn(shape, device="cuda", dtype=dtype)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    rstd = torch.rand(shape[0], device="cuda", dtype=dtype) + 0.5
    fn = weight_gradient
    args = (g, x, rstd)

strat = CUBEK_REDUCE if mode in ("plain", "families") else FUSED_REDUCE
out = {}
for item in payload["configs"]:
    name = item["name"]
    smap = {(int(k) if k != "*" else "*"): v for k, v in item["stage_map"].items()}
    tuning.CACHE.clear()
    torch._dynamo.reset()
    try:
        orig, _, chosen_log = pin_per_stage(strat, smap)
        try:
            f = torch.compile(fn, backend=ci.compile_backend, dynamic=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            f(*args)
            torch.cuda.synchronize()
            first_call_ms = (time.perf_counter() - t0) * 1000.0
            for _ in range(15):
                f(*args)
            torch.cuda.synchronize()
            before_bridge = bridge.launch_count()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(repeats):
                    f(*args)
                torch.cuda.synchronize()
            bridge_launches = bridge.launch_count() - before_bridge
            kernel_us = memset_us = other_us = 0.0
            kernel_count = memset_count = 0
            kernel_names = set()
            for ev in prof.profiler.kineto_results.events():
                if ev.device_type() != torch.autograd.DeviceType.CUDA:
                    continue
                if ev.activity_type() == "gpu_user_annotation":
                    continue
                dur = ev.duration_ns() / 1e3
                ev_name = ev.name()
                if "Memset" in ev_name or "memset" in ev_name:
                    memset_us += dur
                    memset_count += 1
                elif "Memcpy" in ev_name or "memcpy" in ev_name:
                    other_us += dur
                else:
                    kernel_us += dur
                    kernel_count += 1
                    kernel_names.add(ev_name)
            host_samples = []
            for _ in range(7):
                t1 = time.perf_counter_ns()
                for _ in range(100):
                    f(*args)
                host_samples.append((time.perf_counter_ns() - t1) / 100.0 / 1e3)
                torch.cuda.synchronize()
            expected = _expected_impl("cubecl", smap)
            ok, err = _verify_execution(expected, bridge_launches, sorted(kernel_names), chosen_log)
            out[name] = {
                "status": "ok" if ok else "execution_mismatch",
                **({"error": err} if not ok else {}),
                "verified_implementation": expected,
                "bridge_launches_per_call": round(bridge_launches / repeats, 2),
                "cuda_kernel_names": sorted(kernel_names),
                "chosen_stages": chosen_log,
                "first_call_ms": round(first_call_ms, 1),
                "complete_device_us": round((kernel_us + memset_us + other_us) / repeats, 3),
                "cupti_kernel_us": round(kernel_us / repeats, 3),
                "cupti_memset_us": round(memset_us / repeats, 3),
                "cupti_other_us": round(other_us / repeats, 3),
                "kernels_per_call": round(kernel_count / repeats, 2),
                "memsets_per_call": round(memset_count / repeats, 2),
                "warm_host_us": round(statistics.median(host_samples), 2),
            }
        finally:
            tuning.candidates = orig
    except Exception as exc:
        out[name] = {"status": "compile_failed", "error": f"{type(exc).__name__}: {exc}"[-400:]}
print(json.dumps(out))
"""
    with tempfile.TemporaryDirectory() as tmp_cache:
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(REPO)
        env["CUBECL_TORCH_CACHE_DIR"] = tmp_cache
        proc = subprocess.run(
            [
                PYTHON["cubecl"],
                "-c",
                script,
                gpu,
                mode,
                json.dumps(payload),
                str(repeats),
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[-400:]
            return {
                name: {"status": "compile_failed", "error": err} for name, _ in configs
            }
        return json.loads(proc.stdout.strip().splitlines()[-1])


NCU_METRICS = (
    "gpu__time_duration.sum",
    "launch__grid_size",
    "launch__block_size",
    "launch__registers_per_thread",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
)


def _measure_ncu_one(gpu, mode, backend, spec, cache_dir=None):
    with tempfile.TemporaryDirectory() as scratch:
        log = Path(scratch) / "ncu.csv"
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(REPO)
        if cache_dir is not None:
            env["CUBECL_TORCH_CACHE_DIR"] = str(cache_dir)
        proc = None
        for attempt in range(2):
            try:
                proc = subprocess.run(
                    [
                        "ncu",
                        "--nvtx",
                        "--nvtx-include",
                        "target/",
                        "--print-nvtx-rename",
                        "kernel",
                        "--metrics",
                        ",".join(NCU_METRICS),
                        "--csv",
                        "--page",
                        "raw",
                        "--log-file",
                        str(log),
                        PYTHON[backend],
                        "-m",
                        "cubecl_torch.testing.harnesses.stage3_qualify",
                        "_ncu_worker",
                        gpu,
                        mode,
                        backend,
                        json.dumps(spec),
                    ],
                    cwd=REPO,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=90,
                )
                break
            except subprocess.TimeoutExpired:
                if log.exists() and '"ID"' in log.read_text():
                    proc = None
                    break
                if attempt == 1:
                    return {
                        "status": "missing_measurement",
                        "error": "ncu timed out after retry",
                    }
        if proc is not None and proc.returncode != 0:
            return {
                "status": "compile_failed",
                "error": (proc.stderr or proc.stdout)[-400:],
            }
        text = log.read_text() if log.exists() else ""
        if '"ID"' not in text:
            return {"status": "missing_measurement", "error": "no ncu CSV rows"}
        rows = list(csv.DictReader(io.StringIO(text[text.index('"ID"') :])))
        launches = []
        total_us = 0.0
        for r in rows[1:]:
            us = float(r["gpu__time_duration.sum"].replace(",", "")) / 1e3
            total_us += us
            launches.append(
                {
                    "us": round(us, 3),
                    "grid": int(r["launch__grid_size"].replace(",", "")),
                    "block": int(r["launch__block_size"].replace(",", "")),
                    "regs": int(
                        float(r["launch__registers_per_thread"].replace(",", ""))
                    ),
                    "dram_pct": round(
                        float(
                            r[
                                "dram__throughput.avg.pct_of_peak_sustained_elapsed"
                            ].replace(",", "")
                        ),
                        1,
                    ),
                    "warps_pct": round(
                        float(
                            r[
                                "sm__warps_active.avg.pct_of_peak_sustained_active"
                            ].replace(",", "")
                        ),
                        1,
                    ),
                }
            )
        exec_meta = {}
        if proc is not None:
            for line in (proc.stdout or "").splitlines():
                if line.startswith("__EXEC_META__:"):
                    exec_meta = json.loads(line.split(":", 1)[1])
        expected = _expected_impl(backend, spec.get("stage_map"))
        if backend == "cubecl":
            if not exec_meta:
                ok, err = False, "missing __EXEC_META__ from ncu worker"
            else:
                ok, err = _verify_execution(
                    expected,
                    exec_meta.get("bridge_launches", 0),
                    [spec["label"]],
                    exec_meta.get("chosen_stages"),
                )
        else:
            ok, err = True, None
        return {
            "status": "ok" if ok else "execution_mismatch",
            **({"error": err} if not ok else {}),
            "verified_implementation": expected,
            "bridge_launches": exec_meta.get("bridge_launches"),
            "chosen_stages": exec_meta.get("chosen_stages"),
            "kernel_only_us": round(total_us, 3),
            "launches": launches,
        }


def _measure_complete_device_and_host(
    gpu, mode, backend, spec, repeats=40, cache_dir=None
):
    """Measures COMPLETE device execution (sum of ALL CUDA activities per call
    via CUPTI, including memsets, workspace init, and all stages) AND warm host
    dispatch time + cold first-call time, in an isolated subprocess."""
    script = r"""
import json, statistics, sys, time
gpu, mode, backend, spec_json, repeats = sys.argv[1:]
repeats = int(repeats)
spec = json.loads(spec_json)
chosen_log = []
bridge_mod = None

if backend == "cubecl":
    from cubecl_torch.runtime import bridge, guard
    guard.install()
    bridge_mod = bridge
    import torch
    from cubecl_torch.compiler.plan import CUBEK_REDUCE, FUSED_REDUCE
    import cubecl_torch.inductor as ci
    ci.install()
    from cubecl_torch.testing.harnesses.stage3_qualify import _expected_impl, _verify_execution, pin_per_stage
    if spec.get("stage_map") is not None:
        strat = CUBEK_REDUCE if mode in ("plain", "families") else FUSED_REDUCE
        smap = {(int(k) if k != "*" else "*"): v for k, v in spec["stage_map"].items()}
        _, _, chosen_log = pin_per_stage(strat, smap)
    compile_backend = ci.compile_backend
else:
    import torch
    from cubecl_torch.testing.harnesses.stage3_qualify import _expected_impl, _verify_execution
    compile_backend = "inductor"

from cubecl_torch.testing.harnesses.extrema_timing import resolve_cuda_device
dev = resolve_cuda_device(torch, gpu)
torch.cuda.set_device(dev)

dtype = getattr(torch, spec["dtype"])
shape = tuple(spec["shape"])
if mode in ("plain", "families"):
    x = torch.randn(shape, device="cuda", dtype=dtype)
    fn = lambda t: t.sum(-1)
    args = (x,)
else:
    from cubecl_torch.testing.harnesses.fused_reduction_timing import weight_gradient
    g = torch.randn(shape, device="cuda", dtype=dtype)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    rstd = torch.rand(shape[0], device="cuda", dtype=dtype) + 0.5
    fn = weight_gradient
    args = (g, x, rstd)

torch._dynamo.reset()
torch._inductor.config.split_reductions = bool(spec.get("split_reductions", True))
f = torch.compile(fn, backend=compile_backend, dynamic=False)
torch.cuda.synchronize()
t0 = time.perf_counter()
f(*args)
torch.cuda.synchronize()
first_call_ms = (time.perf_counter() - t0) * 1000.0

# Warm clocks.
for _ in range(15):
    f(*args)
torch.cuda.synchronize()

# Complete device time via CUPTI over `repeats` back-to-back calls (all CUDA
# activities: kernels + memsets + copies).
before_bridge = bridge_mod.launch_count() if bridge_mod is not None else 0
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(repeats):
        f(*args)
    torch.cuda.synchronize()
bridge_launches = (bridge_mod.launch_count() - before_bridge) if bridge_mod is not None else 0

kernel_us = 0.0
memset_us = 0.0
other_us = 0.0
kernel_count = 0
memset_count = 0
kernel_names = set()
for ev in prof.profiler.kineto_results.events():
    if ev.device_type() != torch.autograd.DeviceType.CUDA:
        continue
    if ev.activity_type() == "gpu_user_annotation":
        continue
    dur = ev.duration_ns() / 1e3
    name = ev.name()
    if "Memset" in name or "memset" in name:
        memset_us += dur
        memset_count += 1
    elif "Memcpy" in name or "memcpy" in name:
        other_us += dur
    else:
        kernel_us += dur
        kernel_count += 1
        kernel_names.add(name)

# Warm host dispatch time (batch of 100 launches, median of 7 batches).
host_samples = []
for _ in range(7):
    t1 = time.perf_counter_ns()
    for _ in range(100):
        f(*args)
    host_samples.append((time.perf_counter_ns() - t1) / 100.0 / 1e3)
    torch.cuda.synchronize()

expected = _expected_impl(backend, spec.get("stage_map"))
ok, err = _verify_execution(expected, bridge_launches, sorted(kernel_names), chosen_log)
print(json.dumps({
    "status": "ok" if ok else "execution_mismatch",
    **({"error": err} if not ok else {}),
    "verified_implementation": expected,
    "bridge_launches_per_call": round(bridge_launches / repeats, 2),
    "cuda_kernel_names": sorted(kernel_names),
    "chosen_stages": chosen_log,
    "first_call_ms": round(first_call_ms, 1),
    "complete_device_us": round((kernel_us + memset_us + other_us) / repeats, 3),
    "cupti_kernel_us": round(kernel_us / repeats, 3),
    "cupti_memset_us": round(memset_us / repeats, 3),
    "cupti_other_us": round(other_us / repeats, 3),
    "kernels_per_call": round(kernel_count / repeats, 2),
    "memsets_per_call": round(memset_count / repeats, 2),
    "warm_host_us": round(statistics.median(host_samples), 2),
}))
"""
    with tempfile.TemporaryDirectory() as tmp_cache:
        use_cache = str(cache_dir) if cache_dir is not None else tmp_cache
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(REPO)
        env["CUBECL_TORCH_CACHE_DIR"] = use_cache
        proc = subprocess.run(
            [
                PYTHON[backend],
                "-c",
                script,
                gpu,
                mode,
                backend,
                json.dumps(spec),
                str(repeats),
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            return {
                "status": "compile_failed",
                "error": (proc.stderr or proc.stdout)[-400:],
            }
        return json.loads(proc.stdout.strip().splitlines()[-1])


def cmd_timing(gpu, mode, out_path, labels=None, rule_only=False, skip_ncu=False):
    """Measures Triton vs CubeK ``select.rs`` rule vs best qualified candidates
    separating kernel-only ``ncu`` time, complete device execution time (incl.
    workspace memsets), warm host dispatch latency, and cold first-call time."""
    from cubecl_torch.runtime import guard

    guard.install()
    import torch

    from cubecl_torch.runtime import bridge
    from cubecl_torch.testing.harnesses.fused_reduction_timing import (
        SHAPES as WGRAD_SHAPES,
    )

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    if mode == "plain":
        workloads = [
            {"label": f"plain-{dt}-{sh[0]}x{sh[1]}", "dtype": dt, "shape": list(sh)}
            for dt, sh in TIMING_PLAIN_CASES
        ]
    elif mode == "families":
        workloads = [
            {
                "label": f"family-{dt}-{sh[0]}x{sh[1]}"
                + ("" if split_red else "-nosplit"),
                "dtype": dt,
                "shape": list(sh),
                "split_reductions": split_red,
            }
            for dt, sh, split_red in TIMING_FAMILY_CASES
        ]
    else:
        workloads = [
            {"label": f"wgrad-{dt}-{sh[0]}x{sh[1]}", "dtype": dt, "shape": list(sh)}
            for dt in ("float32", "bfloat16")
            for sh in WGRAD_SHAPES
        ]
    if labels:
        want = set(labels)
        workloads = [w for w in workloads if w["label"] in want]

    report = {
        "gpu": gpu,
        "device": torch.cuda.get_device_name(dev),
        "mode": mode,
        "workloads": {},
    }

    for w in workloads:
        label = w["label"]
        print(f"=== Timing {gpu} {label} ===", flush=True)
        triton_ncu = (
            {"status": "skipped", "error": "skip_ncu"}
            if skip_ncu
            else _measure_ncu_one(gpu, mode, "triton", w)
        )
        triton_full = _measure_complete_device_and_host(gpu, mode, "triton", w)
        print(
            f"  {'TRITON':55s} ncu={triton_ncu.get('kernel_only_us')}us "
            f"complete={triton_full.get('complete_device_us')}us "
            f"(memset={triton_full.get('cupti_memset_us')}us) "
            f"host={triton_full.get('warm_host_us')}us "
            f"first={triton_full.get('first_call_ms')}ms",
            flush=True,
        )
        entry = {
            "dtype": w["dtype"],
            "shape": w["shape"],
            "triton": {"ncu": triton_ncu, "complete": triton_full},
            "cubecl": {},
        }
        # Explicitly withdraw CubeK candidates for native_default so the
        # comparison stays reproducible after Stage 3 default admission.
        configs = [
            ("native_default", {"*": "__native_only__"}),
            ("cubek_rule", {"*": "__cubek_rule__"}),
        ]
        if mode in ("plain", "families"):
            rows, cols = w["shape"]
            info = bridge.reduce_candidates(
                dev,
                (rows, cols),
                (cols, 1),
                (rows, 1),
                (1, 1),
                1,
                w["dtype"],
                "float32",
                w["dtype"],
                has_epilogue=False,
            )
            if not rule_only:
                distinct, _, _ = distinct_prepared(info)
                for c in distinct:
                    configs.append((c["name"], {"0": c["name"]}))
            entry["cubek_selected"] = info.get("cubek_selected")
        else:
            # Measure distinct per-family representatives plus cubek_rule on fused wgrad.
            # For 64x1024 (1 stage), measure all distinct non-atomic candidates;
            # for 8192x1280 (2 stages), measure each stage-0 distinct candidate with
            # cubek_rule on stage 1 so we see exact partial-stage performance.
            import cubecl_torch.inductor as ci
            from cubecl_torch.runtime import guard

            guard.install()
            ci.install()
            case = {
                "kind": "weight_gradient",
                "dtype": getattr(torch, w["dtype"]),
                "shape": tuple(w["shape"]),
                "seed": 83,
                "count": 1,
            }
            stages = _capture_fused_stages(dev, case)
            entry["stages"] = [
                {
                    "stage": s["stage"],
                    "outer": s["outer"],
                    "extent": s["extent"],
                    "cubek_selected": s["info"].get("cubek_selected")
                    if s["info"]
                    else None,
                }
                for s in stages
            ]
            if not rule_only and stages and stages[0]["info"] is not None:
                distinct0, _, _ = distinct_prepared(stages[0]["info"])
                for c in distinct0:
                    if len(stages) == 1:
                        configs.append((c["name"], {"0": c["name"]}))
                    else:
                        configs.append(
                            (
                                f"stg0:{c['name']}+stg1:rule",
                                {"0": c["name"], "1": "__cubek_rule__"},
                            )
                        )

        isolated = configs[:2]
        batched = configs[2:]
        batch_ncu = (
            {cname: {"status": "skipped", "error": "skip_ncu"} for cname, _ in batched}
            if skip_ncu
            else (_measure_ncu_batch(gpu, mode, w, batched) if batched else {})
        )
        batch_full = _measure_complete_batch(gpu, mode, w, batched) if batched else {}

        for cname, smap in configs:
            if (cname, smap) in isolated:
                spec = {**w, "stage_map": smap}
                with tempfile.TemporaryDirectory() as shared_cache:
                    full_res = _measure_complete_device_and_host(
                        gpu, mode, "cubecl", spec, cache_dir=shared_cache
                    )
                    ncu_res = (
                        {"status": "skipped", "error": "skip_ncu"}
                        if skip_ncu
                        else _measure_ncu_one(
                            gpu, mode, "cubecl", spec, cache_dir=shared_cache
                        )
                    )
            else:
                ncu_res = batch_ncu[cname]
                full_res = batch_full[cname]
            entry["cubecl"][cname] = {"ncu": ncu_res, "complete": full_res}
            t_us = triton_ncu.get("kernel_only_us")
            c_us = ncu_res.get("kernel_only_us")
            ratio = (c_us / t_us) if (t_us and c_us) else None
            ratio_s = f"{ratio:.2f}x" if ratio is not None else "n/a"
            print(
                f"  {cname:55s} ncu={c_us}us ({ratio_s} Triton {t_us}us) "
                f"complete={full_res.get('complete_device_us')}us "
                f"(memset={full_res.get('cupti_memset_us')}us) "
                f"host={full_res.get('warm_host_us')}us "
                f"first={full_res.get('first_call_ms')}ms",
                flush=True,
            )
            if ncu_res.get("status") != "ok":
                print(
                    f"    [ncu ERROR] {ncu_res.get('status')}: {ncu_res.get('error')}",
                    flush=True,
                )
            if full_res.get("status") != "ok":
                print(
                    f"    [complete ERROR] {full_res.get('status')}: {full_res.get('error')}",
                    flush=True,
                )

        report["workloads"][label] = entry

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def cmd_band_families(gpu, out_path):
    """Runs live Triton-vs-CubeK accuracy band verification across all 4 CubeK
    routine families (UnitDirect, PlaneShuffle, CubeStaged, HypercubeLastArrival)
    on both normal and offset inputs using ``welford_band``'s paired tests."""
    from cubecl_torch.runtime import bridge, guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci
    from cubecl_torch.testing.harnesses import welford_band

    ci.install()
    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    cases = []
    for dt, shape, split_red in TIMING_FAMILY_CASES:
        rows, cols = shape
        trials = 32 if rows <= 32 else (8 if rows <= 512 else 2)
        suffix = "" if split_red else "-nosplit"
        for dist in ("normal", "offset"):
            cases.append(
                {
                    "name": f"family-{dt}-{rows}x{cols}{suffix}-{dist}",
                    "dtype": dt,
                    "shape": [rows, cols],
                    "split_reductions": split_red,
                    "dist": dist,
                    "trials": trials,
                }
            )

    # Measure live Triton errors in the Triton venv with identical CPU seeds
    # and matched split_reductions setting.
    triton_script = r"""
import json, sys, torch
from cubecl_torch.testing.harnesses.extrema_timing import resolve_cuda_device
gpu, cases_json = sys.argv[1:]
cases = json.loads(cases_json)
dev = resolve_cuda_device(torch, gpu)
torch.cuda.set_device(dev)
out = {}
for c in cases:
    dtype = getattr(torch, c["dtype"])
    rows, cols = c["shape"]
    torch._dynamo.reset()
    torch._inductor.config.split_reductions = bool(c["split_reductions"])
    f = torch.compile(lambda t: t.sum(-1), backend="inductor", dynamic=False)
    errs = []
    for t in range(c["trials"]):
        g = torch.Generator(device="cpu").manual_seed(1000 + t)
        x = torch.randn((rows, cols), generator=g, dtype=torch.float32)
        if c["dist"] == "offset":
            x = x + 100.0
        x_dev = x.to(dtype=dtype, device="cuda")
        ref = x_dev.double().sum(-1)
        got = f(x_dev).double()
        errs.extend((got - ref).abs().cpu().tolist())
    out[c["name"]] = errs
print(json.dumps(out))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run(
        [PYTHON["triton"], "-c", triton_script, gpu, json.dumps(cases)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    triton_errs = json.loads(proc.stdout.strip().splitlines()[-1])

    # Spy on bridge launches to record the ACTUAL per-stage executed CubeK
    # candidate(s), never an unsplit reduce_candidates guess.
    executed = []
    orig_sum = bridge.sum_rows_unchecked
    orig_fused = bridge.fused_reduce

    def spy_sum(*args, **kw):
        executed.append(args[4])
        return orig_sum(*args, **kw)

    def spy_fused(*args, **kw):
        executed.append(args[3])
        return orig_fused(*args, **kw)

    bridge.sum_rows_unchecked = spy_sum
    bridge.fused_reduce = spy_fused

    report = {
        "gpu": gpu,
        "device": torch.cuda.get_device_name(dev),
        "kind": "family_row_sum",
        "cases": {},
    }
    try:
        for c in cases:
            name = c["name"]
            dtype = getattr(torch, c["dtype"])
            rows, cols = c["shape"]
            torch._dynamo.reset()
            torch._inductor.config.split_reductions = bool(c["split_reductions"])
            f = torch.compile(
                lambda t: t.sum(-1), backend=ci.compile_backend, dynamic=False
            )
            before_launches = bridge.launch_count()
            first_trial_candidates = []
            c_errs = []
            for t in range(c["trials"]):
                g = torch.Generator(device="cpu").manual_seed(1000 + t)
                x = torch.randn((rows, cols), generator=g, dtype=torch.float32)
                if c["dist"] == "offset":
                    x = x + 100.0
                x_dev = x.to(dtype=dtype, device="cuda")
                ref = x_dev.double().sum(-1)
                if t == 0:
                    executed.clear()
                got = f(x_dev).double()
                if t == 0:
                    first_trial_candidates = list(executed)
                c_errs.extend((got - ref).abs().cpu().tolist())
            bridge_launches = bridge.launch_count() - before_launches
            t_errs = triton_errs[name]
            st = welford_band.sign_test(c_errs, t_errs)
            st["p_mean"] = welford_band.mean_difference(c_errs, t_errs)
            outside = (
                st["nonfinite"] > 0
                or st["p"] < welford_band.ALPHA
                or st["p_mean"] < welford_band.ALPHA
            )
            t_mean = statistics.mean(t_errs)
            c_mean = statistics.mean(c_errs)
            ratio = (
                c_mean / t_mean if t_mean else (1.0 if c_mean == 0 else float("inf"))
            )
            status = (
                "execution_mismatch"
                if bridge_launches <= 0 or not first_trial_candidates
                else ("numerical_failed" if outside else "pass")
            )
            report["cases"][name] = {
                "shape": [rows, cols],
                "dtype": c["dtype"],
                "split_reductions": c["split_reductions"],
                "dist": c["dist"],
                "rows_compared": len(c_errs),
                "executed_candidates": first_trial_candidates,
                "bridge_launches": bridge_launches,
                "status": status,
                "outside": outside,
                "mean_ratio": round(ratio, 4),
                "cubecl_mean": c_mean,
                "triton_mean": t_mean,
                **st,
            }
            exec_s = " + ".join(first_trial_candidates)
            print(
                f"[family-band {gpu}] {name:40s} exec={exec_s:64s} -> {status:16s} "
                f"(ratio={ratio:.4f}, p={st['p']:.3g}, p_mean={st['p_mean']:.3g})",
                flush=True,
            )
    finally:
        bridge.sum_rows_unchecked = orig_sum
        bridge.fused_reduce = orig_fused

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def cmd_varied_fused(gpu, out_path):
    """Benchmarks and checks 7 varied non-RMSNorm fused prologue/epilogue
    workloads against live Inductor+Triton on ``gpu``."""
    script = r"""
import json, sys, torch
import torch.nn.functional as F
from cubecl_torch.testing.harnesses.extrema_timing import resolve_cuda_device
gpu, backend = sys.argv[1:]
if backend == "cubecl":
    from cubecl_torch.runtime import bridge, guard
    guard.install()
    import cubecl_torch.inductor as ci
    ci.install()
    compile_backend = ci.compile_backend
else:
    bridge = None
    compile_backend = "inductor"

dev = resolve_cuda_device(torch, gpu)
torch.cuda.set_device(dev)
g = torch.Generator(device="cpu").manual_seed(42)
def rn(*sh, dt=torch.float32):
    return torch.randn(sh, generator=g, dtype=torch.float32).to(device="cuda", dtype=dt)

cases = [
    ("affine_3in_row_f32", lambda a, b, c: (a * b + c).sum(dim=-1), (rn(512, 2048), rn(512, 2048), rn(512, 2048))),
    ("mse_col_split_f32", lambda x, y: ((x - y) ** 2).sum(dim=0), (rn(4096, 1024), rn(4096, 1024))),
    ("silu_mul_row_f32", lambda x, y: (F.silu(x) * y).sum(dim=-1), (rn(256, 2048), rn(256, 2048))),
    ("bcast_pro_epi_cast_bf16", lambda x, rs, cb, os_, ob: ((x * rs[:, None] + cb[None, :]).sum(dim=-1) * os_ + ob).to(torch.bfloat16), (rn(256, 2048), rn(256), rn(2048), rn(256), rn(256))),
    ("rsqrt_epilogue_f32", lambda x: torch.rsqrt((x * x).sum(dim=-1) * (1.0 / 2048.0) + 1e-5), (rn(256, 2048),)),
    ("3d_mid_axis_f32", lambda x, w: (x * w).sum(dim=1), (rn(16, 256, 512), rn(16, 256, 512))),
    ("3d_multi_axis_f32", lambda x, g_: (x * g_).sum(dim=(0, 1)), (rn(32, 128, 512), rn(32, 128, 512))),
]
out = {}
for name, fn, args in cases:
    torch._dynamo.reset()
    f = torch.compile(fn, backend=compile_backend, dynamic=False)
    for _ in range(15):
        y = f(*args)
    torch.cuda.synchronize()
    before = bridge.launch_count() if bridge else 0
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(40):
            f(*args)
        torch.cuda.synchronize()
    bl = (bridge.launch_count() - before) / 40.0 if bridge else 0.0
    us = sum(
        e.duration_ns() / 1e3
        for e in prof.profiler.kineto_results.events()
        if e.device_type() == torch.autograd.DeviceType.CUDA
        and e.activity_type() != "gpu_user_annotation"
    ) / 40.0
    ref = (
        fn(*[a.double() for a in args])
        if name != "bcast_pro_epi_cast_bf16"
        else ((args[0].double() * args[1].double()[:, None] + args[2].double()[None, :]).sum(dim=-1) * args[3].double() + args[4].double())
    )
    err = (y.double() - ref).abs().mean().item()
    out[name] = {"complete_device_us": round(us, 3), "bridge_launches_per_call": bl, "mean_abs_err": err}
print(json.dumps(out))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    env["PYTHONPATH"] = str(REPO)
    t_res = json.loads(
        subprocess.run(
            [PYTHON["triton"], "-c", script, gpu, "triton"],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    c_res = json.loads(
        subprocess.run(
            [PYTHON["cubecl"], "-c", script, gpu, "cubecl"],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    report = {"gpu": gpu, "device": resolve_device_name(gpu), "cases": {}}
    for name in t_res:
        tu = t_res[name]["complete_device_us"]
        cu = c_res[name]["complete_device_us"]
        te = t_res[name]["mean_abs_err"]
        ce = c_res[name]["mean_abs_err"]
        er = ce / te if te else (1.0 if ce == 0 else float("inf"))
        report["cases"][name] = {
            "triton_us": tu,
            "cubecl_us": cu,
            "speed_ratio": round(cu / tu, 3),
            "bridge_launches_per_call": c_res[name]["bridge_launches_per_call"],
            "triton_mean_abs_err": te,
            "cubecl_mean_abs_err": ce,
            "err_ratio": round(er, 4),
        }
        print(
            f"[varied-fused {gpu}] {name:26s} triton={tu:6.2f}us cubecl={cu:6.2f}us "
            f"({cu / tu:.2f}x) bridge={c_res[name]['bridge_launches_per_call']} "
            f"err_ratio={er:.3f}",
            flush=True,
        )
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bp = sub.add_parser("band-plain")
    p_bp.add_argument("--gpu", default="3080")
    p_bp.add_argument("--out", type=Path)
    p_bp.add_argument("--all", action="store_true", dest="all_cases")
    p_bp.add_argument("--rule-only", action="store_true")
    p_bp.add_argument("names", nargs="*")

    p_bf = sub.add_parser("band-fused")
    p_bf.add_argument("--gpu", default="3080")
    p_bf.add_argument("--out", type=Path)
    p_bf.add_argument("names", nargs="*")

    p_bfam = sub.add_parser("band-families")
    p_bfam.add_argument("--gpu", default="3080")
    p_bfam.add_argument("--out", type=Path)

    p_vf = sub.add_parser("varied-fused")
    p_vf.add_argument("--gpu", default="3080")
    p_vf.add_argument("--out", type=Path)

    p_t = sub.add_parser("timing")
    p_t.add_argument("--gpu", default="3080")
    p_t.add_argument("--mode", choices=("plain", "fused", "families"), required=True)
    p_t.add_argument("--out", type=Path)
    p_t.add_argument("--rule-only", action="store_true")
    p_t.add_argument("--skip-ncu", action="store_true")
    p_t.add_argument("labels", nargs="*")

    p_w = sub.add_parser("_ncu_worker")
    p_w.add_argument("gpu")
    p_w.add_argument("mode")
    p_w.add_argument("backend")
    p_w.add_argument("spec")

    p_wb = sub.add_parser("_ncu_worker_batch")
    p_wb.add_argument("gpu")
    p_wb.add_argument("mode")
    p_wb.add_argument("spec")

    args = parser.parse_args(argv)
    if args.cmd == "band-plain":
        cmd_band_plain(
            args.gpu,
            args.names,
            args.out,
            all_cases_flag=args.all_cases,
            rule_only=args.rule_only,
        )
    elif args.cmd == "band-fused":
        cmd_band_fused(args.gpu, args.names, args.out)
    elif args.cmd == "band-families":
        cmd_band_families(args.gpu, args.out)
    elif args.cmd == "varied-fused":
        cmd_varied_fused(args.gpu, args.out)
    elif args.cmd == "timing":
        cmd_timing(
            args.gpu,
            args.mode,
            args.out,
            args.labels,
            rule_only=args.rule_only,
            skip_ncu=args.skip_ncu,
        )
    elif args.cmd == "_ncu_worker":
        _run_ncu_worker(args.gpu, args.mode, args.backend, args.spec)
    elif args.cmd == "_ncu_worker_batch":
        _run_ncu_worker_batch(args.gpu, args.mode, args.spec)


if __name__ == "__main__":
    main()
