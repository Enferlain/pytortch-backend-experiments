"""Bridged ``cubek_reduce`` and ``cubek_fused_reduce`` pinning helpers and band
runner over CubeK's generic ``ReduceCandidate`` interface.

Pins a specific opaque CubeK candidate name on every reduction its semantic
and physical applicability rules admit, lifting the Stage 2 qualification gate
for experimental evaluation (Stage 2 exactness / Stage 3 band qualification).
"""

import argparse
import json
from pathlib import Path


def _is_pinnable_rejection(reason, legality):
    return reason == legality.CUBEK_UNQUALIFIED_REASON or reason.startswith(
        ("duplicate prepared kernel of ", "not selected by cubek-reduce rule ")
    )


def pin(candidate):
    """Offer reduction kernels the bridged ``CUBEK_REDUCE`` plan for opaque
    ``candidate`` name only, where semantic admission and CubeK physical
    applicability admit it (lifting the Stage 2 qualification hold-out or
    prepared-kernel dedup)."""
    from cubecl_torch.compiler.plan import CUBEK_REDUCE, PhysicalCandidate
    from cubecl_torch.inductor import legality, tuning

    plan = PhysicalCandidate(CUBEK_REDUCE, candidate=candidate)
    orig_candidates = tuning.candidates

    def forced(semantic, scalars, tensors, target, **kwargs):
        accepted, rejected = orig_candidates(
            semantic, scalars, tensors, target, **kwargs
        )
        if semantic["schema"] != 3 or legality.cubek_reason(semantic, scalars, tensors):
            return accepted, rejected
        if any(p == plan for p in accepted):
            return [plan], rejected
        entry = next(
            (r for r in rejected if r["plan"] == plan.to_dict()),
            None,
        )
        if entry is not None and _is_pinnable_rejection(entry["reason"], legality):
            return [plan], [r for r in rejected if r is not entry]
        return accepted, rejected

    tuning.candidates = forced
    return plan


def pin_fused(candidate):
    """Offer reduction kernels the fused ``FUSED_REDUCE`` plan for opaque
    ``candidate`` name only, where semantic admission and CubeK physical
    applicability admit it."""
    from cubecl_torch.compiler.plan import FUSED_REDUCE, PhysicalCandidate
    from cubecl_torch.inductor import legality, tuning

    plan = PhysicalCandidate(FUSED_REDUCE, candidate=candidate)
    orig_candidates = tuning.candidates

    def forced(semantic, scalars, tensors, target, **kwargs):
        accepted, rejected = orig_candidates(
            semantic, scalars, tensors, target, **kwargs
        )
        if semantic["schema"] != 3 or legality.fused_reduce_reason(
            semantic, kwargs.get("layouts")
        ):
            return accepted, rejected
        if any(p == plan for p in accepted):
            return [plan], rejected
        entry = next(
            (r for r in rejected if r["plan"] == plan.to_dict()),
            None,
        )
        if entry is not None and _is_pinnable_rejection(entry["reason"], legality):
            return [plan], [r for r in rejected if r is not entry]
        return accepted, rejected

    tuning.candidates = forced
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", help="opaque CubeK ReduceCandidate name")
    parser.add_argument(
        "--fused",
        action="store_true",
        help="pin a fused reduce candidate over the weight-gradient references",
    )
    parser.add_argument("--gpu", choices=("3080", "3090"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("names", nargs="*")
    options = parser.parse_args(argv)
    from cubecl_torch.runtime import guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci

    ci.install()
    from cubecl_torch.testing.harnesses import welford_band
    from cubecl_torch.testing.harnesses.extrema_timing import DEVICES

    if options.fused:
        from cubecl_torch.testing.harnesses import fused_reduction_reference as ref

        plan = pin_fused(options.candidate)
        kind = "weight_gradient"
        data = ref.DATA[options.gpu or "3090"]
    else:
        from cubecl_torch.testing.harnesses import welford_reference as ref

        plan = pin(options.candidate)
        kind, data = "row_sum", None
    names = options.names or [c["name"] for c in ref.cases() if c["kind"] == kind]
    torch.cuda.set_device(
        next(
            i
            for i in range(torch.cuda.device_count())
            if torch.cuda.get_device_name(i) == DEVICES[options.gpu]
        )
        if options.gpu
        else 0
    )
    rows = welford_band.measure(set(names), ref, data)
    failed = sorted(set(names) - rows.keys())
    for name, row in rows.items():
        if "error" in row:
            print(f"{name}: {row['error'][:110]}")
            failed.append(name)
            continue
        if row["cubecl_selected"] != [welford_band.plan_label(plan)]:
            print(f"{name}: ran {row['cubecl_selected']}")
            failed.append(name)
            continue
        tests = row["sign_test"]
        print(
            f"{name}: outside {row['outside']} "
            + " ".join(f"{k} {t['p']:.3g}/{t['p_mean']:.3g}" for k, t in tests.items())
        )
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(rows, indent=1, sort_keys=True))
    if failed:
        raise SystemExit(f"no verdict for {sorted(failed)}")


if __name__ == "__main__":
    main()
