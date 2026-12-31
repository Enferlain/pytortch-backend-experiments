"""Overlay confinement (task 4.1)."""

import pytest
import torch

from cubecl_torch.testing.fixtures import REPO, run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_lower_layers_do_not_install(tmp_path):
    code = """
import importlib, pathlib
for layer in ("runtime", "compiler"):
    for path in sorted(pathlib.Path("cubecl_torch", layer).glob("*.py")):
        importlib.import_module(".".join(path.with_suffix("").parts).removesuffix(".__init__"))
from cubecl_torch.inductor import overlay
print(json.dumps({
    "installed": overlay.installed(),
    "path": [p for p in torch.__path__ if "inductor-overlay" in p],
    "inductor": [m for m in sys.modules if m.startswith("torch._inductor")],
}))
"""
    prelude = "import json, sys\nimport torch\n"
    result = run_python(code, tmp_path, prelude=prelude)
    assert result == {"installed": False, "path": [], "inductor": []}


def test_unrecorded_pytorch_build_refused(tmp_path):
    code = """
import json, sys
import torch
torch.version.git_version = "0" * 40
from cubecl_torch.inductor import install
try:
    install()
    outcome = "installed"
except RuntimeError as error:
    outcome = str(error)
print(json.dumps({
    "outcome": outcome,
    "inductor": [m for m in sys.modules if m.startswith("torch._inductor")],
}))
"""
    result = run_python(code, tmp_path, prelude="")
    assert "recorded PyTorch wheel commit" in result["outcome"]
    assert result["inductor"] == []


# The one generic edit beyond Stage 1 (4z8.17, narrowed by multi-output-kernels
# group 5): graph casts to FP16/BF16 the user wrote round even without
# precision emulation; casts a decomposition inserted follow Triton.
EXPLICIT_CAST_HUNK = """@@ -1084,0 +1097,11 @@
+    # A graph cast to FP16/BF16 the user wrote is requested rounding: it
+    # materializes even without precision emulation, which only adds the
+    # per-operation barriers eager's storage implies. A cast a
+    # decomposition inserted (its original aten op is not _to_copy) follows
+    # Triton. Without metadata the cast counts as written. Compared by
+    # name: the overlay's op objects are not the tracer's.
+    origin = getattr(V.graph.current_node, 'meta', {}).get('original_aten')
+    written = origin is None or str(origin) in (
+        'aten._to_copy.default',
+        'prims.convert_element_type.default',
+    )
@@ -1086,2 +1109,2 @@
-        config.emulate_precision_casts
-        and (src_dtype in low_pr_fp or dtype in low_pr_fp)
+        (dtype in low_pr_fp and (written or config.emulate_precision_casts))
+        or (config.emulate_precision_casts and src_dtype in low_pr_fp)
"""


# Multi-dim single-operand arg* reductions (4z8.7, F02): keep row-major reduction
# order in ComputedBuffer.simplify_and_reorder so flattened r0_index matches
# PyTorch's logical index even on transposed/permuted inputs.
ARG_REDUCTION_ORDER_HUNK = """@@ -5897,3 +5898,26 @@
-        reduce_ranges, reduce_reindex, _ = simplify_and_reorder(
-            reduce_vars, support_vars, reduce_size, should_merge_loops
-        )
+        if (
+            self.get_reduction_type()
+            in (
+                'argmax',
+                'argmin',
+                'argmax_value',
+                'argmin_value',
+                'argmax_with_value',
+                'argmin_with_value',
+            )
+            and len(reduce_size) > 1
+        ):
+            order = list(range(len(reduce_size)))
+            reduce_ranges = [reduce_size[i] for i in order]
+            reduce_reindex = inverse_reorder(order)
+            if should_merge_loops:
+                reduce_ranges, reindex2, _prune = V.graph.sizevars._simplify_loops(
+                    reduce_vars,
+                    reduce_ranges,
+                    index_prevent_reordering(index_formulas, reduce_vars, reduce_ranges),
+                )
+                reduce_reindex = fuse_reindexing(reduce_reindex, reindex2)
+        else:
+            reduce_ranges, reduce_reindex, _ = simplify_and_reorder(
+                reduce_vars, support_vars, reduce_size, should_merge_loops
+            )
"""


# Online softmax (4x9.10): enable prepare_softmax_online in post_grad for
# CubeCL CUDA backends when config.online_softmax is True.
ONLINE_SOFTMAX_HUNK = """--- a/torch/_inductor/fx_passes/post_grad.py
+++ b/torch/_inductor/fx_passes/post_grad.py
@@ -515,0 +516 @@
+    backend = getattr(config, f"{device_type}_backend")
@@ -519 +520,4 @@
-        and getattr(config, f"{device_type}_backend") == "triton"
+        and (
+            backend == "triton"
+            or (device_type == "cuda" and str(backend).startswith("cubecl_torch_"))
+        )
"""


# Matmul/conv templates (4x9.14): recognize CubeCL template callers in
# MultiTemplateBuffer, defer selection in select_algorithm, guard Triton
# CompilationError imports, and delegate MultiTemplateBuffer fusion/finalization
# to CubeCLScheduling.
MATMUL_TEMPLATE_IR_HUNK = """@@ -6437,0 +6462 @@
+            or bool(getattr(choice, "is_cubecl_template", False))
@@ -6533,0 +6559,11 @@
+        self._render_caller = caller
+
+    def finalize_as_cubecl_caller(self, caller: ChoiceCaller) -> None:
+        if not getattr(caller, "is_cubecl_template", False):
+            raise AssertionError(f"expected CubeCL template caller, got {type(caller)}")
+        if self.get_size() != caller.layout.size:
+            raise AssertionError("Expected self.get_size() == caller.layout.size")
+        if self.get_stride() != caller.layout.stride:
+            raise AssertionError("Expected self.get_stride() == caller.layout.stride")
+        self.make_kernel_render = caller.get_make_kernel_render()
+        self._render_kind = "cubecl"
"""

MATMUL_TEMPLATE_SELECT_HUNK = """--- a/torch/_inductor/select_algorithm.py
+++ b/torch/_inductor/select_algorithm.py
@@ -4090,0 +4091,6 @@
+        if any(getattr(c, "is_cubecl_template", False) for c in choices):
+            from cubecl_torch.inductor.templates import make_cubecl_multi_template_buffer
+
+            multi_buf = make_cubecl_multi_template_buffer(layout, input_nodes, choices)
+            return (torch._inductor.ir.TensorBox.create(multi_buf), None)
+
"""

CONV_TEMPLATE_HUNK = """--- a/torch/_inductor/kernel/conv.py
+++ b/torch/_inductor/kernel/conv.py
@@ -776,0 +777,13 @@
+    if hasattr(V.choices, "maybe_append_conv_choices"):
+        V.choices.maybe_append_conv_choices(
+            choices,
+            x,
+            weight,
+            layout,
+            stride=stride,
+            padding=padding,
+            dilation=dilation,
+            transposed=transposed,
+            output_padding=output_padding,
+            groups=groups,
+        )
@@ -918,16 +931,14 @@
-    torch.ops.aten.convolution_backward.out(
-        out1=None,
-        out2=out,
-        out3=None,
-        grad_output=go_t,
-        input=x_t,
-        weight=dummy_weight,
-        bias_sizes=None,
-        stride=stride,
-        padding=padding,
-        dilation=dilation,
-        transposed=transposed,
-        output_padding=output_padding,
-        groups=groups,
-        output_mask=(False, True, False),
-    )
+    _, dw, _ = torch.ops.aten.convolution_backward(
+        go_t,
+        x_t,
+        dummy_weight,
+        None,
+        list(stride),
+        list(padding),
+        list(dilation),
+        transposed,
+        list(output_padding),
+        groups,
+        (False, True, False),
+    )
+    out.copy_(dw)
@@ -962,16 +973,14 @@
-    torch.ops.aten.convolution_backward.out(
-        out1=out,
-        out2=None,
-        out3=None,
-        grad_output=go_t,
-        input=dummy_input,
-        weight=w_t,
-        bias_sizes=None,
-        stride=stride,
-        padding=padding,
-        dilation=dilation,
-        transposed=transposed,
-        output_padding=output_padding,
-        groups=groups,
-        output_mask=(True, False, False),
-    )
+    dx, _, _ = torch.ops.aten.convolution_backward(
+        go_t,
+        dummy_input,
+        w_t,
+        None,
+        list(stride),
+        list(padding),
+        list(dilation),
+        transposed,
+        list(output_padding),
+        groups,
+        (True, False, False),
+    )
+    out.copy_(dx)
@@ -1200,0 +1210,20 @@
+    if hasattr(V.choices, "maybe_append_conv_backward_choices"):
+        added_dx, added_dw = V.choices.maybe_append_conv_backward_choices(
+            choices_dx,
+            choices_dw,
+            grad_out,
+            input,
+            weight,
+            layout_dx,
+            layout_dw,
+            stride=stride,
+            padding=padding,
+            dilation=dilation,
+            transposed=transposed,
+            output_padding=output_padding,
+            groups=groups,
+            output_mask=output_mask,
+        )
+        has_triton_dx_choices = has_triton_dx_choices or added_dx
+        has_triton_dw_choices = has_triton_dw_choices or added_dw
+
"""

MATMUL_TEMPLATE_SCHEDULER_HUNKS = (
    """@@ -4378,6 +4375,10 @@
 
         self.merge_loops()
         self.finalize_multi_template_buffers()
+        for backend in self.backends.values():
+            hook = getattr(backend, "on_post_finalize_multi_template", None)
+            if hook is not None:
+                hook(self.nodes)
         if (
             config.max_autotune_gemm or config.max_autotune
         ) and use_pipelined_autotuning():
@@ -5502,7 +5503,15 @@
                 node.node, ir.MultiTemplateBuffer
             ):
                 multi_node = node.node
-                if (
+                if any(getattr(c, "is_cubecl_template", False) for c in multi_node.choices):
+                    chosen = self.get_backend(node.get_device()).finalize_cubecl_multi_template(
+                        self, node, multi_node
+                    )
+                    if getattr(chosen, "is_cubecl_template", False):
+                        multi_node.finalize_as_cubecl_caller(chosen)
+                        continue
+                    min_node_unfused = chosen
+                elif (
                     not config.test_configs.force_extern_kernel_in_multi_template
                     and not self._has_layout_conflict_for_template(multi_node)
                 ):
@@ -5703,7 +5712,10 @@
         if has_atomic_add and not is_multi_template:
             return FusionResult.fuse(True)
 
-        from triton.compiler.errors import CompilationError
+        try:
+            from triton.compiler.errors import CompilationError
+        except ImportError:
+            CompilationError = RuntimeError  # type: ignore[misc, assignment]
 
         why = WhyNoFuse(node1, node2)
 
@@ -5746,6 +5758,10 @@
             if not isinstance(multi_node, ir.MultiTemplateBuffer):
                 raise AssertionError(
                     "expected multi_node to be an ir.MultiTemplateBuffer"
+                )
+            if any(getattr(c, "is_cubecl_template", False) for c in multi_node.choices):
+                return self.get_backend(device).decide_template_fusion(
+                    self, node1, node2, multi_node
                 )
             # Check for layout conflicts before committing to Triton template
             if self._has_layout_conflict_for_template(multi_node):
""",
    """@@ -10442,7 +10451,10 @@
         if not config.benchmark_combo_kernel:
             return True
 
-        from triton.compiler.errors import CompilationError
+        try:
+            from triton.compiler.errors import CompilationError
+        except ImportError:
+            CompilationError = RuntimeError  # type: ignore[misc, assignment]
 
         ms1, path1_list = 0.0, []
         node_benchmark_results = {}
""",
)


def test_installed_files_untouched_and_patch_extends_stage1(tmp_path):
    code = """
import hashlib, json, pathlib, sys
import torch
root = pathlib.Path(torch.__file__).resolve().parent / "_inductor"
def digests():
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
before = digests()
import cubecl_torch.inductor as ci
ci.install()
f = torch.compile(lambda x: torch.sin(x) + 1, backend=ci.compile_backend)
x = torch.randn(1000, device="cuda")
assert torch.allclose(f(x), torch.sin(x) + 1, rtol=0, atol=1e-6)
overlay = [p for p in torch.__path__ if "inductor-overlay" in p]
patch = (pathlib.Path(overlay[0]).parent / "pytorch.patch").read_text()
print(json.dumps({"unchanged": before == digests(), "count": len(before),
                  "overlay": overlay, "patch": patch}))
"""
    result = run_python(code, tmp_path, prelude="")
    assert result["unchanged"] and result["count"] > 100
    assert len(result["overlay"]) == 1 and result["overlay"][0].startswith(
        str(tmp_path)
    )
    stage1 = (REPO / "cubecl_torch/testing/data/stage1_pytorch.patch").read_text()
    patch = result["patch"]
    for hunk in (
        EXPLICIT_CAST_HUNK,
        ARG_REDUCTION_ORDER_HUNK,
        ONLINE_SOFTMAX_HUNK,
        MATMUL_TEMPLATE_IR_HUNK,
        CONV_TEMPLATE_HUNK,
        MATMUL_TEMPLATE_SELECT_HUNK,
        *MATMUL_TEMPLATE_SCHEDULER_HUNKS,
    ):
        assert hunk in patch
        patch = patch.replace(hunk, "")
    # Compensate line offsets shifted in scheduler.py by the inserted hunks.
    patch = patch.replace("@@ -9302,16 +9318,9 @@", "@@ -9302,16 +9299,9 @@")
    patch = patch.replace("@@ -10589,6 +10601,13 @@", "@@ -10589,6 +10579,13 @@")
    assert patch == stage1
