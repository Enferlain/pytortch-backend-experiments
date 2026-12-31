"""Reproducible isolated live-wheel Inductor copy, never edit shared torch files.

The edited copy lives under ``<cache root>/inductor-overlay/<wheel commit>/``,
built in a private staging directory and published by an atomic rename, so
concurrent processes never see a partial tree. Install it before anything
imports ``torch._inductor``; only the Inductor backend entry point does.
"""

import difflib
import hashlib
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import torch

_INSTALLED = None
_LOCK = threading.Lock()
EXPECTED = "5c4886908584029761b579af026dcfb627c84070"


def install(*, precision_casts=True):
    """Install the local overlay; disable precision fixes only for legacy probes."""
    with _LOCK:
        _install(precision_casts)


def _install(precision_casts):
    global _INSTALLED
    if _INSTALLED is not None:
        if precision_casts != _INSTALLED:
            raise RuntimeError("overlay already installed with other precision options")
        return
    if torch.version.git_version != EXPECTED:
        raise RuntimeError(
            "the Inductor overlay requires the recorded PyTorch wheel commit"
        )
    if any(
        n == "torch._inductor" or n.startswith("torch._inductor.") for n in sys.modules
    ):
        raise RuntimeError("install the Inductor overlay before importing Inductor")
    src = Path(torch.__file__).resolve().parent / "_inductor"
    from cubecl_torch.runtime.cache import cache_root

    root = cache_root() / "inductor-overlay" / EXPECTED
    root.mkdir(parents=True, exist_ok=True)
    # Requirements belong to the scheduling implementation selected by the
    # existing constructor registration (including its config-dependent factory).
    gate = """        if not has_triton():
            if (
                device.type == "cuda"
                and (device_props := torch.cuda.get_device_properties(device)).major < 7
            ):
                raise GPUTooOldForTriton(device_props, inspect.currentframe())
            elif is_gpu(device.type) and not device.type == "mps":
                raise TritonMissing(inspect.currentframe())

        return device_scheduling(self)
"""
    edits = {
        "fx_passes/post_grad.py": [
            (
                """    return (
        config.online_softmax
        and device_type in ["cuda", "xpu"]
        and getattr(config, f"{device_type}_backend") == "triton"
    )""",
                """    backend = getattr(config, f"{device_type}_backend")
    return (
        config.online_softmax
        and device_type in ["cuda", "xpu"]
        and (
            backend == "triton"
            or (device_type == "cuda" and str(backend).startswith("cubecl_torch_"))
        )
    )""",
            ),
        ],
        "choices.py": [
            (
                "    def reduction_split_factor(\n",
                '''    def reduction_split_factor_with_extents(
        self, device, reduction_numel_hint, numel_hint, inner_reduction,
        *, reduction_numel, numel,
    ):
        """Choose a split with symbolic extents available for scheduling guards.

        The default preserves existing hint-only heuristics and overrides.
        """
        return self.reduction_split_factor(
            device, reduction_numel_hint, numel_hint, inner_reduction
        )

    def prepare_reduction_split(self, device, reduction_numel, numel, reduction_numel_hint, numel_hint):
        """Optional scheduling guards, including hint-only early-return paths."""

    def reduction_split_factor(
''',
            ),
        ],
        "ir.py": [
            (
                "        numel_hint = V.graph.sizevars.optimization_hint(numel)\n",
                "        numel_hint = V.graph.sizevars.optimization_hint(numel)\n        V.choices.prepare_reduction_split(device, reduction_numel, numel, reduction_numel_hint, numel_hint)\n",
            ),
            (
                "V.choices.reduction_split_factor, device, inner_reduction=True",
                "V.choices.reduction_split_factor_with_extents, device, inner_reduction=True, reduction_numel=reduction_numel, numel=numel",
            ),
            (
                "V.choices.reduction_split_factor, device, inner_reduction=False",
                "V.choices.reduction_split_factor_with_extents, device, inner_reduction=False, reduction_numel=reduction_numel, numel=numel",
            ),
            (
                """        reduce_ranges, reduce_reindex, _ = simplify_and_reorder(
            reduce_vars, support_vars, reduce_size, should_merge_loops
        )
""",
                """        if (
            self.get_reduction_type()
            in (
                'argmax',
                'argmin',
                'argmax_value',
                'argmin_value',
                'argmax_with_value',
                'argmin_with_value',
            )
            and len(reduce_size) > 1
        ):
            order = list(range(len(reduce_size)))
            reduce_ranges = [reduce_size[i] for i in order]
            reduce_reindex = inverse_reorder(order)
            if should_merge_loops:
                reduce_ranges, reindex2, _prune = V.graph.sizevars._simplify_loops(
                    reduce_vars,
                    reduce_ranges,
                    index_prevent_reordering(index_formulas, reduce_vars, reduce_ranges),
                )
                reduce_reindex = fuse_reindexing(reduce_reindex, reindex2)
        else:
            reduce_ranges, reduce_reindex, _ = simplify_and_reorder(
                reduce_vars, support_vars, reduce_size, should_merge_loops
            )
""",
            ),
            (
                """        self._output_plannable = all(
            isinstance(choice, TritonTemplateCallerBase)
            or _is_output_plannable_nvgemm_choice(choice)
            or (
                isinstance(choice, torch._inductor.select_algorithm.ExternKernelCaller)
                and choice.has_out_variant
            )
            for choice in unfiltered_choices
        )""",
                """        self._output_plannable = all(
            isinstance(choice, TritonTemplateCallerBase)
            or _is_output_plannable_nvgemm_choice(choice)
            or bool(getattr(choice, "is_cubecl_template", False))
            or (
                isinstance(choice, torch._inductor.select_algorithm.ExternKernelCaller)
                and choice.has_out_variant
            )
            for choice in unfiltered_choices
        )""",
            ),
            (
                """    def finalize_as_nvgemm_caller(self, caller: ChoiceCaller) -> None:
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        if not isinstance(caller, NVUniversalGemmCaller):
            raise AssertionError(f"expected NVUniversalGemmCaller, got {type(caller)}")
        if self.get_size() != caller.layout.size:
            raise AssertionError("Expected self.get_size() == caller.layout.size")
        if self.get_stride() != caller.layout.stride:
            raise AssertionError("Expected self.get_stride() == caller.layout.stride")
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "nvgemm"
        self._render_caller = caller""",
                """    def finalize_as_nvgemm_caller(self, caller: ChoiceCaller) -> None:
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        if not isinstance(caller, NVUniversalGemmCaller):
            raise AssertionError(f"expected NVUniversalGemmCaller, got {type(caller)}")
        if self.get_size() != caller.layout.size:
            raise AssertionError("Expected self.get_size() == caller.layout.size")
        if self.get_stride() != caller.layout.stride:
            raise AssertionError("Expected self.get_stride() == caller.layout.stride")
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "nvgemm"
        self._render_caller = caller

    def finalize_as_cubecl_caller(self, caller: ChoiceCaller) -> None:
        if not getattr(caller, "is_cubecl_template", False):
            raise AssertionError(f"expected CubeCL template caller, got {type(caller)}")
        if self.get_size() != caller.layout.size:
            raise AssertionError("Expected self.get_size() == caller.layout.size")
        if self.get_stride() != caller.layout.stride:
            raise AssertionError("Expected self.get_stride() == caller.layout.stride")
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "cubecl"
        self._render_caller = caller""",
            ),
        ],
        "kernel/conv.py": [
            (
                """    node, _ = autotune_select_algorithm("convolution", choices, args, layout)
    return node""",
                """    if hasattr(V.choices, "maybe_append_conv_choices"):
        V.choices.maybe_append_conv_choices(
            choices,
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
    node, _ = autotune_select_algorithm("convolution", choices, args, layout)
    return node""",
            ),
            (
                """    torch.ops.aten.convolution_backward.out(
        out1=None,
        out2=out,
        out3=None,
        grad_output=go_t,
        input=x_t,
        weight=dummy_weight,
        bias_sizes=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        transposed=transposed,
        output_padding=output_padding,
        groups=groups,
        output_mask=(False, True, False),
    )""",
                """    _, dw, _ = torch.ops.aten.convolution_backward(
        go_t,
        x_t,
        dummy_weight,
        None,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
        (False, True, False),
    )
    out.copy_(dw)""",
            ),
            (
                """    torch.ops.aten.convolution_backward.out(
        out1=out,
        out2=None,
        out3=None,
        grad_output=go_t,
        input=dummy_input,
        weight=w_t,
        bias_sizes=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        transposed=transposed,
        output_padding=output_padding,
        groups=groups,
        output_mask=(True, False, False),
    )""",
                """    dx, _, _ = torch.ops.aten.convolution_backward(
        go_t,
        dummy_input,
        w_t,
        None,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
        (True, False, False),
    )
    out.copy_(dx)""",
            ),
            (
                """    # Fallback when no TRITON choices available, i.e., ndim != 2, backend config = ATEN,...
    if not has_triton_dx_choices and not has_triton_dw_choices:""",
                """    if hasattr(V.choices, "maybe_append_conv_backward_choices"):
        added_dx, added_dw = V.choices.maybe_append_conv_backward_choices(
            choices_dx,
            choices_dw,
            grad_out,
            input,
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
        has_triton_dx_choices = has_triton_dx_choices or added_dx
        has_triton_dw_choices = has_triton_dw_choices or added_dw

    # Fallback when no TRITON choices available, i.e., ndim != 2, backend config = ATEN,...
    if not has_triton_dx_choices and not has_triton_dw_choices:""",
            ),
        ],
        "select_algorithm.py": [
            (
                """        if return_multi_template and (config.max_autotune or config.max_autotune_gemm):""",
                """        if any(getattr(c, "is_cubecl_template", False) for c in choices):
            from cubecl_torch.inductor.templates import make_cubecl_multi_template_buffer

            multi_buf = make_cubecl_multi_template_buffer(layout, input_nodes, choices)
            return (torch._inductor.ir.TensorBox.create(multi_buf), None)

        if return_multi_template and (config.max_autotune or config.max_autotune_gemm):""",
            ),
        ],
        "scheduler.py": [
            (
                gate,
                """        backend = device_scheduling(self)
        backend.check_backend_available(device)
        return backend
""",
            ),
            ("import inspect\n", ""),
            ("from torch.utils._triton import has_triton\n", ""),
            ("from .exc import GPUTooOldForTriton, TritonMissing\n", ""),
            (
                "class BaseScheduling:  # noqa: docstring_linter\n",
                '''class BaseScheduling:  # noqa: docstring_linter
    def check_backend_available(self, device: torch.device) -> None:
        """Validate selected compiler dependencies; raise an actionable error.

        Called once per device by Scheduler.create_backend, before grouping.
        Constructors must remain safe for feature queries with scheduler=None.
        """

''',
            ),
            (
                """            if isinstance(node, SchedulerNode) and isinstance(
                node.node, ir.MultiTemplateBuffer
            ):
                multi_node = node.node
                if (
                    not config.test_configs.force_extern_kernel_in_multi_template
                    and not self._has_layout_conflict_for_template(multi_node)
                ):""",
                """            if isinstance(node, SchedulerNode) and isinstance(
                node.node, ir.MultiTemplateBuffer
            ):
                multi_node = node.node
                if any(getattr(c, "is_cubecl_template", False) for c in multi_node.choices):
                    chosen = self.get_backend(node.get_device()).finalize_cubecl_multi_template(
                        self, node, multi_node
                    )
                    if getattr(chosen, "is_cubecl_template", False):
                        multi_node.finalize_as_cubecl_caller(chosen)
                        continue
                    min_node_unfused = chosen
                elif (
                    not config.test_configs.force_extern_kernel_in_multi_template
                    and not self._has_layout_conflict_for_template(multi_node)
                ):""",
            ),
            (
                """        from triton.compiler.errors import CompilationError

        why = WhyNoFuse(node1, node2)""",
                """        try:
            from triton.compiler.errors import CompilationError
        except ImportError:
            CompilationError = RuntimeError  # type: ignore[misc, assignment]

        why = WhyNoFuse(node1, node2)""",
            ),
            (
                """            if not isinstance(multi_node, ir.MultiTemplateBuffer):
                raise AssertionError(
                    "expected multi_node to be an ir.MultiTemplateBuffer"
                )
            # Check for layout conflicts before committing to Triton template""",
                """            if not isinstance(multi_node, ir.MultiTemplateBuffer):
                raise AssertionError(
                    "expected multi_node to be an ir.MultiTemplateBuffer"
                )
            if any(getattr(c, "is_cubecl_template", False) for c in multi_node.choices):
                return self.get_backend(device).decide_template_fusion(
                    self, node1, node2, multi_node
                )
            # Check for layout conflicts before committing to Triton template""",
            ),
            (
                """        from triton.compiler.errors import CompilationError

        ms1, path1_list = 0.0, []""",
                """        try:
            from triton.compiler.errors import CompilationError
        except ImportError:
            CompilationError = RuntimeError  # type: ignore[misc, assignment]

        ms1, path1_list = 0.0, []""",
            ),
            (
                """        self.finalize_multi_template_buffers()""",
                """        self.finalize_multi_template_buffers()
        for backend in self.backends.values():
            hook = getattr(backend, "on_post_finalize_multi_template", None)
            if hook is not None:
                hook(self.nodes)""",
            ),
        ],
        "codegen/triton.py": [
            (
                "    kernel_type: type[Any] = TritonKernel\n",
                """    def check_backend_available(self, device: torch.device) -> None:
        import inspect
        from torch.utils._triton import has_triton
        from ..exc import GPUTooOldForTriton, TritonMissing
        from ..utils import is_gpu

        if not has_triton():
            if (
                device.type == "cuda"
                and (device_props := torch.cuda.get_device_properties(device)).major < 7
            ):
                raise GPUTooOldForTriton(device_props, inspect.currentframe())
            elif is_gpu(device.type) and device.type != "mps":
                raise TritonMissing(inspect.currentframe())

    kernel_type: type[Any] = TritonKernel
""",
            ),
        ],
    }
    for file in [
        "codegen/cuda_combined_scheduling.py",
        "codegen/xpu/xpu_combined_scheduling.py",
    ]:
        marker = "    def get_backend_features(self, device: torch.device) -> OrderedSet[BackendFeature]:\n"
        edits[file] = [
            (
                marker,
                """    def check_backend_available(self, device: torch.device) -> None:
        self._triton_scheduling.check_backend_available(device)

"""
                + marker,
            )
        ]
    precision_files = set()
    if precision_casts:
        from cubecl_torch.inductor.precision import source_edits

        precision_edits = source_edits()
        precision_files.update(precision_edits)
        edits.update(precision_edits)
    patches = []
    hashes = {}
    edited = {}
    for file, replacements in edits.items():
        before = (src / file).read_text()
        after = before
        for old, new in replacements:
            if after.count(old) != 1:
                raise RuntimeError(f"source drift: {file}")
            after = after.replace(old, new)
        edited[file] = after
        # New precision hunks use zero context so a blank unified-diff context
        # marker is not recorded as trailing whitespace in this tracked artifact.
        context = (
            0
            if file in precision_files
            or file
            in {
                "choices.py",
                "ir.py",
                "kernel/conv.py",
                "select_algorithm.py",
                "fx_passes/post_grad.py",
            }
            else 3
        )
        patches.extend(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                fromfile="a/torch/_inductor/" + file,
                tofile="b/torch/_inductor/" + file,
                n=context,
            )
        )
        hashes[file] = {
            "original": hashlib.sha256(before.encode()).hexdigest(),
            "patched": hashlib.sha256(after.encode()).hexdigest(),
        }
    manifest = json.dumps(hashes, indent=2)
    variant = "precision-" if precision_casts else "legacy-"
    final = root / (variant + hashlib.sha256(manifest.encode()).hexdigest()[:16])
    if not _published(final, manifest):
        _publish(src, edited, "".join(patches), manifest, root, final)
    torch.__path__.insert(0, str(final / "torch"))
    _INSTALLED = precision_casts


def _published(final, manifest):
    try:
        return (final / "overlay.json").read_text() == manifest
    except OSError:
        return False


def _publish(src, edited, patch, manifest, root, final):
    staging = Path(tempfile.mkdtemp(prefix="staging.", dir=root))
    try:
        dest = staging / "torch/_inductor"
        shutil.copytree(
            src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        for file, text in edited.items():
            (dest / file).write_text(text)
        (staging / "pytorch.patch").write_text(patch)
        (staging / "overlay.json").write_text(manifest)
        try:
            staging.rename(final)
        except OSError:
            # Another process published the same edited tree first.
            if not _published(final, manifest):
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def installed():
    return _INSTALLED is not None
