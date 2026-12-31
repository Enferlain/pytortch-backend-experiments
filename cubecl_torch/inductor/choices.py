"""Experimental guards for split/no-split regimes, not a new split planner."""

import hashlib
from pathlib import Path

import sympy
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.select_algorithm import ExternKernelChoice
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

from cubecl_torch.inductor.diagnostics import TraceLog
from cubecl_torch.inductor.templates import (
    maybe_make_cubecl_conv_backward_callers,
    maybe_make_cubecl_conv_caller,
    maybe_make_cubecl_matmul_caller,
)

EVENTS = TraceLog()


class CubeCLChoices(InductorChoices):
    def __init__(self, *, guarded_splits: bool = True):
        super().__init__()
        self._guarded_splits = bool(guarded_splits)

    @staticmethod
    def uuid():
        return (
            "cubecl-split-regimes-v2:"
            + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        )

    def get_template_configs(
        self,
        kernel_inputs,
        templates,
        op_name,
        kwarg_overrides=None,
    ):
        choices = super().get_template_configs(
            kernel_inputs,
            templates,
            op_name,
            kwarg_overrides=kwarg_overrides,
        )
        # Inject one metadata-only CubeCL template caller alongside the ATen
        # extern choice (zero compile/benchmark cost at lowering time). Firing
        # only when an ExternKernelChoice is in `templates` guarantees we inject
        # once per op even when `tuned_addmm` invokes `get_template_configs` twice.
        if (
            op_name in ("mm", "addmm", "bmm", "baddbmm")
            and any(isinstance(t, ExternKernelChoice) for t in templates)
            and kernel_inputs.device_type == "cuda"
            and str(config.cuda_backend).startswith("cubecl_torch_")
        ):
            layout = kernel_inputs.output_layout(flexible=False)
            cubecl_caller = maybe_make_cubecl_matmul_caller(
                op_name, kernel_inputs, layout
            )
            if cubecl_caller is not None:
                choices.append(cubecl_caller)
        return choices

    def maybe_append_conv_choices(
        self,
        choices,
        x,
        weight,
        layout,
        *,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    ):
        if (
            layout.device is None
            or layout.device.type != "cuda"
            or not str(config.cuda_backend).startswith("cubecl_torch_")
        ):
            return
        caller = maybe_make_cubecl_conv_caller(
            x,
            weight,
            layout,
            stride=stride,
            padding=padding,
            dilation=dilation,
            transposed=transposed,
            output_padding=output_padding,
            groups=groups,
        )
        if caller is not None:
            choices.append(caller)

    def maybe_append_conv_backward_choices(
        self,
        choices_dx,
        choices_dw,
        grad_out,
        x,
        weight,
        layout_dx,
        layout_dw,
        *,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    ):
        if not str(config.cuda_backend).startswith("cubecl_torch_"):
            return False, False
        dx_caller, dw_caller = maybe_make_cubecl_conv_backward_callers(
            grad_out,
            x,
            weight,
            layout_dx,
            layout_dw,
            stride=stride,
            padding=padding,
            dilation=dilation,
            transposed=transposed,
            output_padding=output_padding,
            groups=groups,
            output_mask=output_mask,
        )
        added_dx = False
        added_dw = False
        if dx_caller is not None:
            choices_dx.append(dx_caller)
            added_dx = True
        if dw_caller is not None:
            choices_dw.append(dw_caller)
            added_dw = True
        return added_dx, added_dw

    def prepare_reduction_split(
        self, device, reduction_numel, numel, reduction_numel_hint, numel_hint
    ):
        if not self._guarded_splits:
            return
        # Guard original single-axis extents, not Inductor-generated partial
        # extents. Partials retain the captured logical split within this regime.
        sizes = V.graph.sizevars
        guarded = []
        if not hasattr(self, "planning_hints"):
            self.planning_hints = {}
        if (
            isinstance(reduction_numel, sympy.Symbol)
            and device.type == "cuda"
            and not free_unbacked_symbols((reduction_numel, numel))
        ):
            props = DeviceProperties.create(device)
            enough_outputs = sympy.Ge(numel, 2 * props.multi_processor_count)
            has_outputs = bool(sizes.evaluate_expr(enough_outputs))
            guarded.append([str(enough_outputs), has_outputs])
            if not has_outputs:
                # Only SM count affects the inherited threshold on major >=10.
                below_sm_count = False
                if props.major is not None and props.major >= 10:
                    predicate = sympy.Lt(numel, props.multi_processor_count)
                    below_sm_count = bool(sizes.evaluate_expr(predicate))
                    guarded.append([str(predicate), below_sm_count])
                threshold = self._inner_reduction_no_split_threshold(
                    props, numel_hint, props.multi_processor_count
                )
                predicate = sympy.Le(reduction_numel, threshold)
                short = bool(sizes.evaluate_expr(predicate))
                guarded.append([str(predicate), short])
                # Candidate buckets reuse the frozen outer buckets and
                # the default heuristic's private-work quantum. They are not
                # universal optimal thresholds. Representative planning hints
                # prevent the first size inside a bucket changing its topology.
                small_outer = sympy.Le(numel, 31)
                is_small = bool(sizes.evaluate_expr(small_outer))
                guarded.append([str(small_outer), is_small])
                if isinstance(numel, sympy.Symbol):
                    if props.major is not None and props.major >= 10:
                        if below_sm_count:
                            self.planning_hints[numel] = (
                                8
                                if is_small
                                else min(64, props.multi_processor_count - 1)
                            )
                        else:
                            # Keep planned_x >= multi_processor_count so
                            # `_inner_reduction_no_split_threshold` does not drop
                            # from 40960 to 32768 and falsely split `anchor = 40960`.
                            self.planning_hints[numel] = props.multi_processor_count
                    else:
                        self.planning_hints[numel] = 8 if is_small else 64
                anchor = threshold if short else None
                if not short:
                    quantum = props.warp_size_or_default**2 * 8
                    # Nine is the measured 65K reference's split count; it is
                    # an experimental representative, not a universal minimum.
                    first = max(9, config.min_num_split) * quantum
                    middle = 1 << (first - 1).bit_length()
                    for boundary in sorted({first, middle, 1048576}):
                        predicate = sympy.Le(reduction_numel, boundary)
                        fits = bool(sizes.evaluate_expr(predicate))
                        guarded.append([str(predicate), fits])
                        if fits:
                            anchor = boundary
                            break
                if anchor is not None:
                    self.planning_hints[reduction_numel] = anchor
                else:
                    self.planning_hints.pop(reduction_numel, None)
                    self.planning_hints.pop(numel, None)
        EVENTS.append(
            {
                "event": "split_regime_guard",
                "outer": str(numel),
                "reduction_extent": str(reduction_numel),
                "outer_hint": numel_hint,
                "reduction_hint": reduction_numel_hint,
                "guards": guarded,
                "planning_anchor": self.planning_hints.get(reduction_numel),
                "policy": self.uuid(),
            }
        )

    def reduction_split_factor_with_extents(
        self,
        device,
        reduction_numel_hint,
        numel_hint,
        inner_reduction,
        *,
        reduction_numel,
        numel,
    ):
        if not self._guarded_splits:
            return super().reduction_split_factor_with_extents(
                device,
                reduction_numel_hint,
                numel_hint,
                inner_reduction,
                reduction_numel=reduction_numel,
                numel=numel,
            )
        props = DeviceProperties.create(device)
        planning = (
            getattr(self, "planning_hints", {})
            if inner_reduction and numel_hint < 2 * props.multi_processor_count
            else {}
        )
        planned_r = int(
            V.graph.sizevars.optimization_hint(
                sympy.sympify(reduction_numel).xreplace(planning)
            )
        )
        planned_x = int(
            V.graph.sizevars.optimization_hint(sympy.sympify(numel).xreplace(planning))
        )
        split = super().reduction_split_factor_with_extents(
            device,
            planned_r,
            planned_x,
            inner_reduction,
            reduction_numel=reduction_numel,
            numel=numel,
        )
        EVENTS.append(
            {
                "event": "split_regime",
                "outer": str(numel),
                "reduction_extent": str(reduction_numel),
                "outer_hint": numel_hint,
                "reduction_hint": reduction_numel_hint,
                "planning_reduction_hint": planned_r,
                "planning_outer_hint": planned_x,
                "inner": inner_reduction,
                "split": split,
                "policy": self.uuid(),
            }
        )
        return split
