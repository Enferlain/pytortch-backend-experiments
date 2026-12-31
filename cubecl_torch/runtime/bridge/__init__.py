"""CubeCL's CUDA runtime and CubeK on PyTorch's memory and streams.

Loads the bridge library (``native/bridge``, built by ``native/build.sh``).
Every launch:

- runs on the current stream of the tensors' device, and is on it when the
  call returns, so PyTorch's work before and after it on that stream is
  ordered around it;
- borrows the tensors' storage for the call only. Like PyTorch's own ops and
  Inductor's Triton kernels, it does not record the tensors on the stream: a
  caller that frees a tensor while another stream still uses it records it
  there itself (``Tensor.record_stream``). Recording by the bridge is opt-in:
  ``record_stream=True`` on a call, or ``CUBECL_TORCH_BRIDGE_RECORD_STREAM=1``
  when the module loads, makes it the default;
- takes CubeCL's own device memory (launch metadata, workspaces) from
  PyTorch's caching allocator on the launch's stream, so allocator statistics
  and graph capture cover it.

CubeK's reduce candidates are consumed generically through
``reduce_candidates`` / ``fused_reduce_candidates`` (backed by
``ReduceCandidate::list(hw)``) and launched by their opaque candidate name.

Only PyTorch's own streams (the default stream and pooled streams) are
accepted: CubeCL keeps a slot for each stream it is given for the life of the
process, and an external stream can be destroyed under it.

Kernels compile in this process on first launch, through CubeCL's C++ dialect
and the NVRTC library and headers of ``runtime/toolkit.py``.
"""

from cubecl_torch.runtime.bridge import ffi as _ffi
from cubecl_torch.runtime.bridge.caches import (  # noqa: F401
    _BoundedSnapshotCache,
    _PreparedHandleCache,
)
from cubecl_torch.runtime.bridge.candidates import (  # noqa: F401
    _COMPOSED_CANDIDATES_CACHE,
    _COMPOSED_SELECT_CACHE,
    _FUSED_CANDIDATES_CACHE,
    _REDUCE_CANDIDATES_CACHE,
    SUPPORTED_FLOATS,
    _composed_reduce_candidates_cached,
    _composed_reduce_select_cached,
    _device_index,
    _fused_reduce_candidates_cached,
    _fused_reduce_candidates_entry,
    _index_workspace_meta,
    _reduce_candidates_cached,
    _reduce_candidates_entry,
    _span_bytes,
    _validate_workspace_tensor,
    _workspace_args,
    _workspace_args_indexed,
    allocate_workspace,
    composed_reduce_candidates,
    fused_reduce_candidates,
    reduce_candidates,
)
from cubecl_torch.runtime.bridge.conv import (
    CONV_OP_BACKWARD_DATA,
    CONV_OP_BACKWARD_WEIGHT,
    CONV_OP_FORWARD,
    DEFAULT_CONV_SHORTLIST_BUDGET,
    conv_candidates,
    is_capture_safe_conv_layout,
    launch_prepared_conv,
    materialize_capture_safe_conv_operand,
    prepare_conv,
    prepare_fused_conv,
)
from cubecl_torch.runtime.bridge.ffi import (  # noqa: F401
    _ADDED_OBSERVERS,
    _ALLOCATE,
    _CALLBACK_REFS,
    _CALLBACKS,
    _COMPILED,
    _DTYPE_INFO,
    _ENTRY,
    _FREE,
    _I64_TYPES,
    _KERNELS,
    _LAUNCH_COUNTER,
    _LOCK,
    _MAX_STREAM_CACHE,
    _NARROW_MAX_BYTES,
    _NULL_I64_PTR,
    _OBSERVED_DEVICES,
    _OBSERVER_LOCK,
    _TLS,
    _U64_TYPES,
    ALIGNMENT,
    RECORD_STREAM,
    STALE_HANDLE_ERROR,
    BridgeError,
    _allocate,
    _check,
    _device,
    _dtype_name,
    _dtype_name_and_bytes,
    _free,
    _i64_array,
    _launch,
    _load,
    _numerics,
    _observe,
    _pack_scalars,
    _read_owned_json,
    _read_owned_str,
    _stream,
    _u64_array,
    compiled_kernel,
    launch_count,
    library,
    library_path,
    set_observer,
    test_add_one,
)
from cubecl_torch.runtime.bridge.launch import (  # noqa: F401
    _composed_reduce_launch_validated,
    _fused_reduce_validated,
    _reduce_launch_raw,
    _validate_composed_runtime,
    composed_reduce_launch,
    fused_reduce,
    reduce_launch,
    sum_rows,
    sum_rows_unchecked,
)
from cubecl_torch.runtime.bridge.matmul import (
    DEFAULT_MATMUL_SHORTLIST_BUDGET,
    get_matmul_workspace,
    launch_prepared_matmul,
    materialize_capture_safe_matmul_operand,
    matmul_candidates,
    prepare_fused_matmul,
    prepare_matmul,
)
from cubecl_torch.runtime.bridge.prepared import (  # noqa: F401
    _launch_prepared_raw,
    _prepare_composed_reduce_raw,
    _prepare_fused_reduce_raw,
    _prepare_reduce_raw,
    prepare_composed_reduce,
    prepare_reduce,
    prepared_count,
    release_prepared,
)
from cubecl_torch.runtime.bridge.scan import (  # noqa: F401
    _launch_prepared_scan_validated,
    _scan_launch_validated,
    prepare_scan,
    scan_launch,
    scan_workspace_words,
)
from cubecl_torch.runtime.bridge.sort import (  # noqa: F401
    _launch_prepared_sort_validated,
    _sort_launch_validated,
    prepare_sort,
    sort_check,
    sort_launch,
)

__all__ = [
    "ALIGNMENT",
    "CONV_OP_BACKWARD_DATA",
    "CONV_OP_BACKWARD_WEIGHT",
    "CONV_OP_FORWARD",
    "DEFAULT_CONV_SHORTLIST_BUDGET",
    "DEFAULT_MATMUL_SHORTLIST_BUDGET",
    "RECORD_STREAM",
    "STALE_HANDLE_ERROR",
    "SUPPORTED_FLOATS",
    "BridgeError",
    "allocate_workspace",
    "compiled_kernel",
    "composed_reduce_candidates",
    "composed_reduce_launch",
    "conv_candidates",
    "fused_reduce",
    "fused_reduce_candidates",
    "get_matmul_workspace",
    "is_capture_safe_conv_layout",
    "launch_count",
    "launch_prepared_conv",
    "launch_prepared_matmul",
    "library",
    "library_path",
    "materialize_capture_safe_conv_operand",
    "materialize_capture_safe_matmul_operand",
    "matmul_candidates",
    "prepare_composed_reduce",
    "prepare_conv",
    "prepare_fused_conv",
    "prepare_fused_matmul",
    "prepare_matmul",
    "prepare_reduce",
    "prepare_scan",
    "prepare_sort",
    "prepared_count",
    "reduce_candidates",
    "reduce_launch",
    "release_prepared",
    "scan_launch",
    "scan_workspace_words",
    "set_observer",
    "sort_check",
    "sort_launch",
    "sum_rows",
    "sum_rows_unchecked",
    "test_add_one",
]


def __getattr__(name):
    # Forward rebound globals dynamically so callers never observe stale snapshots.
    if name in ("_LIBRARY", "_OBSERVED_DEVICES_SNAP"):
        return getattr(_ffi, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
