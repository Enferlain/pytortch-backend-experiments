"""Suite-wide pytest configuration, strict tier classification, and auto-marking.

Every ``test_*.py`` under ``cubecl_torch/testing/`` belongs to exactly one
primary tier (``cpu``, ``gpu_core``, or ``gpu_full``), enforced by
``test_suite_organization.py``:

- ``cpu``: fast offline/CPU-only tests (no CUDA GPU needed).
- ``gpu_core``: fast core GPU contract, bridge, fast-dispatch, graph-capture,
  template, and virtual-arch suite (also used by ``scripts/cloud_qualify.py``).
- ``gpu_full``: broader GPU op-family, dtype, and heavy compilation coverage.

Secondary capability markers (``slow``, ``gpu_traps``, ``multi_gpu``,
``triton_ref``, ``virtual_arch``) are attached automatically so callers can
filter precisely with ``pytest -m ...`` or ``scripts/test.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# A first-use candidate failing its comparison raises instead of being excluded
# (tuning.STRICT_ENV): the corpus and the suite have no expected exclusions.
os.environ.setdefault("CUBECL_TORCH_STRICT_CANDIDATES", "1")

CPU_TEST_FILES: tuple[str, ...] = (
    "test_composed_reduce_legality.py",
    "test_contract_inventory.py",
    "test_coverage_inventory.py",
    "test_cubek_legality.py",
    "test_dtype_consistency.py",
    "test_fallback_policy.py",
    "test_fused_reduce_legality.py",
    "test_layers.py",
    "test_manifest_check.py",
    "test_native_matrix.py",
    "test_ptx_equivalence.py",
    "test_runtime_cache.py",
    "test_suite_organization.py",
    "test_toolkit.py",
)

GPU_CORE_TEST_FILES: tuple[str, ...] = (
    "test_runtime_trace_gil.py",
    "test_bridge.py",
    "test_prepared_bridge.py",
    "test_fast_dispatch.py",
    "test_warm_dispatch_runtime.py",
    "test_cubek_bridged.py",
    "test_composed_reduce_bridge.py",
    "test_welford_compose.py",
    "test_online_softmax.py",
    "test_scan.py",
    "test_sort.py",
    "test_cuda_graph_capture.py",
    "test_bridge_matmul.py",
    "test_matmul_templates.py",
    "test_bridge_conv.py",
    "test_conv_templates.py",
    "test_contracts_effects.py",
    "test_compile_during_execution.py",
    "test_cross_feature_interactions.py",
    "test_multi_gpu.py",
    "test_ops.py",
    "test_virtual_arch_extrapolation.py",
)

GPU_FULL_TEST_FILES: tuple[str, ...] = (
    "test_admission_paths.py",
    "test_bucketize.py",
    "test_cache_identity.py",
    "test_compiler_binding.py",
    "test_compiler_determinism.py",
    "test_compiler_source.py",
    "test_composed_reduce_selection.py",
    "test_contracts_compiler.py",
    "test_contracts_descriptors.py",
    "test_contracts_fp.py",
    "test_contracts_frontend.py",
    "test_contracts_overlay.py",
    "test_contracts_runtime.py",
    "test_contracts_scalar_values.py",
    "test_contracts_tuning.py",
    "test_cubek_route.py",
    "test_dynamic_symbolic_indexing.py",
    "test_effects_mutation_scatter.py",
    "test_fallback_aot.py",
    "test_float64_storage.py",
    "test_float_arithmetic.py",
    "test_float_extrema.py",
    "test_float_remainder.py",
    "test_float_rounding.py",
    "test_float_sign_exponent.py",
    "test_float_transcendental.py",
    "test_fp8_storage.py",
    "test_fused_reduce_bridge.py",
    "test_fused_reduce_selection.py",
    "test_graceful_fallback.py",
    "test_index_expr_completeness.py",
    "test_indirect_reductions.py",
    "test_inductor_backend.py",
    "test_inductor_overlay.py",
    "test_integer_arithmetic.py",
    "test_multi_dim_reductions.py",
    "test_multi_output.py",
    "test_multi_reduction_compose.py",
    "test_multi_reduction_fixtures.py",
    "test_narrow_integer_storage.py",
    "test_node_fallback.py",
    "test_operand_layout.py",
    "test_reduction_argmax_argmin.py",
    "test_reduction_combiners.py",
    "test_reduction_extrema.py",
    "test_reduction_int_bool_prod_any_xor.py",
    "test_reduction_welford.py",
    "test_rejections.py",
    "test_rng_coverage.py",
    "test_runtime_launch.py",
    "test_runtime_provenance.py",
    "test_runtime_validation.py",
    "test_warm_dispatch_inductor.py",
    "test_wide_workgroups.py",
)

VIRTUAL_ARCH_TEST_FILES: frozenset[str] = frozenset(
    {"test_virtual_arch_extrapolation.py"}
)

_CPU_SET = frozenset(CPU_TEST_FILES)
_GPU_CORE_SET = frozenset(GPU_CORE_TEST_FILES)
_GPU_FULL_SET = frozenset(GPU_FULL_TEST_FILES)

_MULTI_GPU_NODE_NAMES = frozenset(
    {
        "test_each_device",
        "test_cross_device_preserves_current_device",
        "test_cross_device_fast_dispatch_restores_current_device",
    }
)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Attach primary tier and capability markers to every collected test item."""
    del config
    for item in items:
        filename = Path(str(item.path)).name
        if filename in _CPU_SET:
            item.add_marker(pytest.mark.cpu)
        elif filename in _GPU_CORE_SET:
            item.add_marker(pytest.mark.gpu_core)
        elif filename in _GPU_FULL_SET:
            item.add_marker(pytest.mark.gpu_full)

        if filename in VIRTUAL_ARCH_TEST_FILES:
            item.add_marker(pytest.mark.virtual_arch)

        base_name = item.name.partition("[")[0]
        if base_name in _MULTI_GPU_NODE_NAMES:
            item.add_marker(pytest.mark.multi_gpu)

        for mark in item.iter_markers(name="skipif"):
            reason = str(mark.kwargs.get("reason", ""))
            if "CUBECL_TORCH_SLOW" in reason:
                item.add_marker(pytest.mark.slow)
            if "CUBECL_TORCH_GPU_TRAPS" in reason:
                item.add_marker(pytest.mark.gpu_traps)
            if "needs two GPUs" in reason or "at least 2 CUDA devices" in reason:
                item.add_marker(pytest.mark.multi_gpu)
            if "Triton reference venv" in reason:
                item.add_marker(pytest.mark.triton_ref)
