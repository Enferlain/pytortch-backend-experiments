"""Load artifacts and launch them on PyTorch storage and the current stream.

Lifetime: CUDA modules stay loaded for the process (asynchronous launches can
outlive Python wrappers). By default, caller-owned tensors follow PyTorch
operator lifetime semantics (no implicit ``record_stream``; callers record on
cross-stream handoffs). Opt-in recording of caller tensors is enabled via
``record_stream=True`` per call or ``CUBECL_RECORD_STREAM=1`` /
``CUBECL_TORCH_BRIDGE_RECORD_STREAM=1`` at module load. Internally owned
metadata buffers are always recorded on the launching stream so they remain
valid across ``LoadedKernel`` destruction and metadata cache eviction while GPU
work is queued. CUDA graph capture is supported via capture-pool metadata
allocation and parameter-only device writes (``cuda_ptx_write_words``).
"""

import contextlib
import ctypes as C
import re
import threading
import time
from collections import deque
from contextlib import contextmanager

import torch

from cubecl_torch.runtime import dtypes, fast_dispatch, native, trace, validation
from cubecl_torch.runtime.artifact import check_provenance
from cubecl_torch.runtime.rules import RuleDomainError, evaluate
from cubecl_torch.runtime.validation import ALIGN_CLASS

_STORAGE_DTYPE_NAMES = (
    "float32",
    "float64",
    "float16",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e5m2",
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
)
STORAGE_DTYPES = {
    name: dtypes.BY_NAME[name].torch_dtype for name in _STORAGE_DTYPE_NAMES
}
DTYPE_ELEM_SIZES = {
    dtypes.BY_NAME[name].torch_dtype: dtypes.BY_NAME[name].itemsize
    for name in _STORAGE_DTYPE_NAMES
}
RESOURCE_NAMES = (
    "device_max_threads",
    "plane_width",
    "multiprocessors",
    "threads_per_sm",
    "function_max_threads",
    "active_blocks_per_sm",
)
GRID_LIMIT = 2147483647 * 256
MAX_LAYOUT_CACHE = 256
MAX_METADATA_CACHE = 256
_MAX_STREAM_CACHE = 64

# Default caller-tensor recording policy (aligned with runtime/bridge.py).
RECORD_STREAM = validation.RECORD_STREAM

# Thread-local scratch: zero shared mutable buffers across free-threaded calls.
_TLS = threading.local()
_METADATA_POOLS: dict[int, tuple[tuple[int, int], threading.Lock]] = {}
_METADATA_POOLS_LOCK = threading.Lock()


def _metadata_pool(device_index):
    """Process-lifetime private allocator pool handle + per-device lock for
    cached kernel metadata.

    Isolates ``LoadedKernel._metadata`` entries from any active caller or
    Inductor ``cudagraph_trees`` private memory pool (e.g. during
    ``CUDAWarmupNode.run()``), preventing ``check_memory_pool`` untracked-tensor
    failures while keeping full ``CUDACachingAllocator`` / ``record_stream``
    semantics. Uses a raw ``graph_pool_handle()`` with baseline ``use_count == 1``
    rather than ``torch.cuda.MemPool`` so interpreter shutdown after a sticky
    CUDA device trap never invokes ``~MemPool() -> cuMemFree_v2 -> std::terminate()``.
    The per-device lock serializes ``_cuda_beginAllocateCurrentThreadToPool``
    across concurrent free-threaded 3.14t callers on the same device.
    """
    entry = _METADATA_POOLS.get(device_index)
    if entry is not None:
        return entry
    with _METADATA_POOLS_LOCK:
        entry = _METADATA_POOLS.get(device_index)
        if entry is None:
            pool_id = torch.cuda.graph_pool_handle()
            # Pin baseline use_count == 1 for process lifetime (never released
            # in a C++ destructor on poisoned CUDA contexts).
            torch._C._cuda_beginAllocateCurrentThreadToPool(device_index, pool_id)
            try:
                pass
            finally:
                torch._C._cuda_endAllocateToPool(device_index, pool_id)
            entry = (pool_id, threading.Lock())
            _METADATA_POOLS[device_index] = entry
        return entry


@contextlib.contextmanager
def _use_metadata_pool(device_index):
    pool_id, pool_lock = _metadata_pool(device_index)
    with pool_lock:
        torch._C._cuda_beginAllocateCurrentThreadToPool(device_index, pool_id)
        try:
            yield
        finally:
            torch._C._cuda_endAllocateToPool(device_index, pool_id)
            torch._C._cuda_releasePool(device_index, pool_id)


def _tls_error_buf():
    buf = getattr(_TLS, "error_buf", None)
    if buf is None:
        buf = C.create_string_buffer(2048)
        _TLS.error_buf = buf
    return buf


def _tls_bound_devices():
    bound = getattr(_TLS, "bound_devices", None)
    if bound is None:
        bound = set()
        _TLS.bound_devices = bound
    return bound


def _tls_current_stream(device_index):
    """Returns ``(torch.cuda.Stream, raw_stream_int)`` for ``device_index``
    using a bounded per-thread cache over PyTorch's current stream tuple."""
    streamdata = torch._C._cuda_getCurrentStream(device_index)
    cache = getattr(_TLS, "stream_cache", None)
    if cache is None:
        cache = {}
        _TLS.stream_cache = cache
    entry = cache.get(streamdata)
    if entry is None:
        if len(cache) >= _MAX_STREAM_CACHE:
            cache.clear()
        stream = torch.cuda.Stream(
            stream_id=streamdata[0],
            device_index=streamdata[1],
            device_type=streamdata[2],
        )
        entry = (stream, stream.cuda_stream)
        cache[streamdata] = entry
    return entry


class _MetadataEntry:
    __slots__ = ("complete", "data_ptr", "ready", "tensor")

    def __init__(self, tensor, ready):
        self.tensor = tensor
        self.data_ptr = tensor.data_ptr()
        self.ready = ready
        self.complete = False


class LaunchContractError(ValueError):
    """A launch was refused because its arguments violate the artifact contract.

    ``kind`` names the mismatch class: ``arguments``, ``scalar``, ``device``,
    ``dtype``, ``layout`` (shape, stride or offset span), ``extent``, ``alias`` or ``resources``.
    """

    def __init__(self, kind, message):
        super().__init__(f"{message} [{kind} mismatch]")
        self.kind = kind


def _capturing(device):
    """Whether ``device``'s current stream is capturing (not the current device's)."""
    dev_idx = (
        device.index
        if isinstance(device, torch.device) and device.index is not None
        else (
            device
            if isinstance(device, int)
            else torch.cuda._utils._get_device_index(device, optional=True)
        )
    )
    prev = torch._C._cuda_getDevice()
    if prev != dev_idx:
        torch._C._cuda_setDevice(dev_idx)
        try:
            return torch._C._cuda_isCurrentStreamCapturing()
        finally:
            torch._C._cuda_maybeExchangeDevice(prev)
    return torch._C._cuda_isCurrentStreamCapturing()


def _check_signature(artifact):
    signature = re.search(
        rb"\.entry\s+" + re.escape(artifact.entry.encode()) + rb"\s*\((.*?)\)",
        artifact.ptx,
        re.DOTALL,
    )
    count = len(artifact.tensors) + 1
    if (
        not signature
        or len(re.findall(rb"\.param\s+\.u64", signature[1])) != count
        or len(re.findall(rb"\.param", signature[1])) != count
    ):
        raise LaunchContractError("arguments", "PTX does not match the pointer ABI")


def _geometry_scalar_slots(artifact):
    """Scalar slot indices referenced by layouts, guards, extent, or grid."""
    slots = set()
    for param in artifact.tensors:
        for expr in param.size:
            validation.rule_scalar_slots(expr, slots)
        for expr in param.stride:
            validation.rule_scalar_slots(expr, slots)
        validation.rule_scalar_slots(param.offset, slots)
        for wi in param.write_indices:
            if isinstance(wi, dict) and "index" in wi:
                validation.rule_scalar_slots(wi["index"], slots)
    if artifact.loop_bounds:
        for bound in artifact.loop_bounds.values():
            validation.rule_scalar_slots(bound, slots)
    for guard in artifact.guards:
        for rule in guard.rules:
            validation.rule_scalar_slots(rule, slots)
    validation.rule_scalar_slots(artifact.extent, slots)
    validation.rule_scalar_slots(artifact.launch.grid, slots)
    return tuple(sorted(slots))


def _native_key_slots(artifact):
    """Full union of scalar slots affecting layout, extent, guards, grid,
    write-confinement, and metadata info words (F01)."""
    slots = set(_geometry_scalar_slots(artifact))
    for rule in artifact.info_scalars:
        validation.rule_scalar_slots(rule, slots)
    return tuple(sorted(slots))


class LoadedKernel(fast_dispatch.FastDispatchBase):
    """An artifact loaded on one device.

    ``launch_check(scalars, tensors)`` is an optional front-end admission hook
    run before each enqueue; it raises to refuse a launch. It is not part of
    the cached contract.
    """

    def __init__(self, artifact, device=0, *, launch_check=None):
        check_provenance(artifact.provenance)
        _check_signature(artifact)
        self.artifact = artifact
        self._launch_check_fn = None
        self._provable_aligns = None
        self._external_launch_check = False
        self._fast_version = 0
        if isinstance(device, int):
            self.device = torch.device("cuda", device)
        elif device.index is None:
            torch.cuda.init()
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = device
        self._device_index = self.device.index
        self.native = native.launcher()
        native.metadata_library()
        self.handle = C.c_void_p()
        error = C.create_string_buffer(2048)
        with torch.cuda.device(self.device):
            torch.cuda.init()
            # Establish PyTorch's primary context using its native allocation path
            # (already active when called inside CUDA graph capture). Route through
            # _use_metadata_pool so lazy loading during cudagraph_trees warmup does
            # not touch the graph's private memory pool.
            if not torch._C._cuda_isCurrentStreamCapturing():
                with _use_metadata_pool(self._device_index):
                    torch.empty(1, device=self.device)
            started = time.perf_counter()
            if self.native.cuda_ptx_load(
                artifact.ptx,
                artifact.entry.encode(),
                C.byref(self.handle),
                error,
                len(error),
            ):
                raise RuntimeError(error.value.decode())
            self.load_ms = (time.perf_counter() - started) * 1000
            values = (C.c_int * 3)()
            if self.native.cuda_ptx_kernel_attributes(
                self.handle, values, error, len(error)
            ):
                raise RuntimeError(error.value.decode())
            self.attributes = dict(
                zip(
                    (
                        "registers_per_thread",
                        "static_shared_bytes",
                        "local_bytes_per_thread",
                    ),
                    values,
                    strict=True,
                )
            )
            values = (C.c_int * 6)()
            if self.native.cuda_ptx_resources(
                self.handle,
                artifact.threads,
                artifact.launch.shared_bytes,
                values,
                error,
                len(error),
            ):
                raise RuntimeError(error.value.decode())
        self.resources = dict(zip(RESOURCE_NAMES, values, strict=True))
        if artifact.threads > min(values[0], values[4]) or (
            artifact.plane_width and artifact.plane_width != values[1]
        ):
            raise LaunchContractError("resources", "unsupported target physical plan")
        self.resources["theoretical_occupancy"] = (
            values[5] * artifact.threads / values[3]
        )
        self._init_contract_state(artifact, launch_check)
        self._fast_key_slots = _native_key_slots(artifact)
        self._cuda_ptx_launch_ptr = int(
            C.cast(self.native.cuda_ptx_launch, C.c_void_p).value
        )
        self._fast_enabled = bool(
            self._fast_init(
                self._device_index,
                self._num_tensors,
                self._num_scalars,
                self._fast_key_slots,
                self._float,
                self._positive,
            )
        )

    @classmethod
    def contract_only(cls, artifact, device=0, *, resources=None, launch_check=None):
        """Construct a validation-only ``LoadedKernel`` contract without loading
        PTX or a CUDA module (used by zero-tuning bridged CubeK kernels)."""
        self = cls.__new__(cls)
        self.artifact = artifact
        self._launch_check_fn = None
        self._provable_aligns = None
        self._external_launch_check = False
        self._fast_version = 0
        if isinstance(device, int):
            self.device = torch.device("cuda", device)
        elif device.index is None:
            torch.cuda.init()
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = device
        self._device_index = self.device.index
        self.native = None
        self.handle = None
        self.load_ms = 0.0
        self.attributes = {}
        self.resources = dict(resources) if resources is not None else {}
        self._init_contract_state(artifact, launch_check)
        self._fast_key_slots = ()
        self._cuda_ptx_launch_ptr = 0
        self._fast_enabled = False
        return self

    def _init_contract_state(self, artifact, launch_check):
        self._lock = threading.RLock()
        self._launch_counter = validation.ShardedCounter()
        # Bounded FIFO caches with atomic immutable snapshot publication for
        # lock-free steady-state reads under free-threaded CPython.
        self._layouts = {}
        self._layouts_order = deque()
        self._layouts_snap = {}
        self._metadata = {}
        self._metadata_order = deque()
        self._metadata_snap = {}
        self._tensors = tuple(
            (p, STORAGE_DTYPES[p.dtype], DTYPE_ELEM_SIZES[STORAGE_DTYPES[p.dtype]])
            for p in artifact.tensors
        )
        self._num_tensors = len(self._tensors)
        self._outputs = tuple(
            i
            for i, p in enumerate(artifact.tensors)
            if p.access in ("write", "read_write")
        )
        self._outputs_set = frozenset(self._outputs)
        self._positive = tuple(s.positive for s in artifact.scalars)
        self._float = tuple(s.dtype == "float64" for s in artifact.scalars)
        self._num_scalars = len(self._positive)
        self._geom_slots = _geometry_scalar_slots(artifact)
        self._info_rules = tuple(artifact.info_scalars)
        self._info_direct_slots = (
            tuple(r["slot"] for r in self._info_rules)
            if self._info_rules
            and all(r.get("op") == "scalar" for r in self._info_rules)
            else None
        )
        self._pointer_type = C.c_uint64 * (self._num_tensors + 1)
        self._dimensions = (C.c_uint * 3)(*artifact.launch.block)
        self._shared = artifact.launch.shared_bytes
        self._call_pointers = None
        self._prepared = None
        self._in_prepared = False
        self._for_batch_tid = 0
        self.launch_check = launch_check

        # Precompute geometry-invariant layout when no geometry/guard/grid rule
        # depends on runtime scalars (static kernels and operand-scalar-only kernels).
        self._static_layout = None
        if not self._geom_slots:
            try:
                self._static_layout = self._evaluate_layout((0,) * self._num_scalars)
            except (LaunchContractError, RuleDomainError):
                self._static_layout = None

    @property
    def launch_check(self):
        return self._launch_check_fn

    @launch_check.setter
    def launch_check(self, hook):
        with self._lock:
            provable = (
                getattr(hook, "_cubecl_provable_aligns", None)
                if hook is not None
                else None
            )
            is_external = hook is not None and provable is None
            if is_external != self._external_launch_check:
                if is_external:
                    self._fast_bypass_enter()
                else:
                    self._fast_bypass_exit()
                self._external_launch_check = is_external
            if provable != self._provable_aligns or is_external:
                self._fast_version += 1
                self._fast_invalidate(self._fast_version)
            self._launch_check_fn = hook
            self._provable_aligns = provable

    @property
    def launch_count(self):
        return self._launch_counter.value + self._fast_launch_count()

    def _build_tensor_specs(self, packed_scalars, *, extra_req_aligns=None):
        """Build per-tensor fast-dispatch specs from this kernel's resolved
        layout contract, or return ``None`` if the contract form is unsupported."""
        (
            layouts,
            n,
            expected,
            storage_spans,
            _span_elems,
            grid,
            span_bytes_tuple,
            views_tuple,
        ) = self._layout(packed_scalars)
        if not n:
            return None
        exp_map = {}
        for buf, numel, _msg in expected:
            idx = self._num_tensors + buf if buf < 0 else buf
            val = int(numel)
            if idx in exp_map and exp_map[idx] != val:
                return None
            exp_map[idx] = val
        sspan_map = {}
        for buf, declared, _msg in storage_spans:
            prev = sspan_map.get(buf, -1)
            sspan_map[buf] = max(prev, int(declared))
        specs = []
        for i, (
            size,
            stride,
            _off,
            _se,
            s_bytes,
            dtype,
            elem_size,
            lay_err,
            align,
        ) in enumerate(layouts):
            if lay_err is not None or len(size) > 8:
                return None
            st_code = fast_dispatch.scalar_type_code(dtype)
            if st_code is None:
                return None
            req_align = int(align)
            if extra_req_aligns is not None:
                req_align = max(req_align, int(extra_req_aligns[i]))
            specs.append(
                (
                    st_code,
                    int(elem_size),
                    req_align,
                    1 if i in self._outputs_set else 0,
                    1 if views_tuple[i] is not None else 0,
                    tuple(int(s) for s in size),
                    tuple(int(s) for s in stride),
                    int(s_bytes),
                    int(exp_map.get(i, -1)),
                    int(sspan_map.get(i, -1)),
                )
            )
        return int(n), int(grid), tuple(specs), span_bytes_tuple

    def _build_native_contract(self, packed_scalars, entry):
        """Build immutable resolved native PTX contract tuple for C++ fast
        dispatch, or ``None`` if the contract form is unsupported."""
        if (
            not self._fast_enabled
            or self._external_launch_check
            or entry is None
            or not entry.complete
        ):
            return None
        built = self._build_tensor_specs(
            packed_scalars, extra_req_aligns=self._provable_aligns
        )
        if built is None:
            return None
        n, grid, specs, _span_bytes = built
        if not grid:
            return None
        return (
            n,
            specs,
            int(self.handle.value),
            self._cuda_ptx_launch_ptr,
            grid,
            tuple(int(d) for d in self.artifact.launch.block),
            int(self._shared),
            entry.tensor,
            1 if RECORD_STREAM else 0,
        )

    def slots(self, scalars):
        """Launch scalars as i64 metadata slot values (float64 values as their bits)."""
        return validation.pack_scalars(
            scalars, self._float, self._positive, check_domain=False
        )

    def geometry(self, scalars):
        if self._static_layout is not None and not self._geom_slots:
            return self._static_layout[4]
        return evaluate(self.artifact.launch.grid, self.slots(scalars))

    def _layout(self, packed_scalars):
        """Geometry-scalar-only rule results, bounded FIFO with lock-free reads;
        never caches tensor or storage facts, and excludes ordinary operand scalars."""
        if self._static_layout is not None:
            return self._static_layout
        geom_key = tuple(packed_scalars[i] for i in self._geom_slots)
        cached = self._layouts_snap.get(geom_key)
        if cached is not None:
            return cached
        try:
            value = self._evaluate_layout(packed_scalars)
        except RuleDomainError as error:
            # Overflow or zero divisor outside a guard: refused all the same.
            raise LaunchContractError("extent", str(error)) from error
        with self._lock:
            existing = self._layouts.get(geom_key)
            if existing is not None:
                return existing
            if len(self._layouts) >= MAX_LAYOUT_CACHE:
                oldest = self._layouts_order.popleft()
                self._layouts.pop(oldest, None)
            self._layouts[geom_key] = value
            self._layouts_order.append(geom_key)
            self._layouts_snap = dict(self._layouts)
        return value

    def _evaluate_layout(self, scalars):
        artifact = self.artifact
        layouts = []
        views = []
        span_elems_list = []
        span_bytes_list = []
        linear_bound = None
        reduction_bound = None
        if artifact.loop_bounds is not None:
            try:
                linear_bound = evaluate(artifact.loop_bounds["linear"], scalars)
                if "reduction" in artifact.loop_bounds:
                    reduction_bound = evaluate(
                        artifact.loop_bounds["reduction"], scalars
                    )
            except (RuleDomainError, KeyError, ValueError, TypeError):
                linear_bound = None
                reduction_bound = None
        for param, dtype, elem_size in self._tensors:
            size = tuple(evaluate(v, scalars) for v in param.size)
            stride = tuple(evaluate(v, scalars) for v in param.stride)
            offset = evaluate(param.offset, scalars)
            layout_error = None
            if offset < 0 or any(s < 0 for s in size) or any(s < 0 for s in stride):
                layout_error = "direct layout has negative offset, size, or stride"
            elif param.access in (
                "write",
                "read_write",
            ) and not validation.layout_is_injective(size, stride):
                layout_error = (
                    "writable tensor layout is non-injective (broadcast or overlapping)"
                )
            elif (
                param.access == "read_write" or param.partial_write
            ) and not validation.write_indices_injective_and_confined(
                param.write_indices,
                size,
                stride,
                offset,
                scalars,
                linear_bound,
                reduction_bound,
            ):
                layout_error = "read_write or partial_write store indices are not provably injective and confined"
            if layout_error is not None:
                s_elems = 0
                s_bytes = 0
            else:
                s_elems = validation.span_elems(size, stride, offset)
                s_bytes = s_elems * elem_size
            layouts.append(
                (
                    size,
                    stride,
                    offset,
                    s_elems,
                    s_bytes,
                    dtype,
                    elem_size,
                    layout_error,
                    param.alignment,
                )
            )
            if (
                layout_error is None
                and param.access in ("write", "read_write")
                and validation.store_indices_confined_to_view(
                    param.write_indices,
                    size,
                    stride,
                    offset,
                    scalars,
                    linear_bound,
                    reduction_bound,
                )
            ):
                views.append((size, stride, elem_size, offset))
            else:
                views.append(None)
            span_elems_list.append(s_elems)
            span_bytes_list.append(s_bytes)
        expected = []
        storage_spans = []
        for guard in artifact.guards:
            try:
                values = tuple(evaluate(r, scalars) for r in guard.rules)
            except RuleDomainError as error:
                raise LaunchContractError("extent", guard.message) from error
            if guard.kind == "output_numel":
                buffer = -1 if guard.buffer is None else guard.buffer
                expected.append((buffer, values[0], guard.message))
            elif guard.kind == "range":
                (value,) = values
                if (guard.minimum is not None and value < guard.minimum) or (
                    guard.maximum is not None and value > guard.maximum
                ):
                    raise LaunchContractError("extent", guard.message)
            elif guard.kind == "storage_span":
                (declared,) = values
                buf_idx = guard.buffer
                if (
                    buf_idx is None
                    or declared < 0
                    or declared > span_elems_list[buf_idx]
                ):
                    raise LaunchContractError("extent", guard.message)
                storage_spans.append((buf_idx, declared, guard.message))
            elif guard.kind == "stride_product":
                extent_val, stride_val = values
                if (
                    extent_val < 0
                    or stride_val < 0
                    or (
                        extent_val > 1
                        and guard.maximum is not None
                        and (extent_val - 1) * stride_val > guard.maximum
                    )
                ):
                    raise LaunchContractError("extent", guard.message)
            elif values not in guard.allowed:
                raise LaunchContractError("extent", guard.message)
        n = evaluate(artifact.extent, scalars)
        if not 0 <= n <= GRID_LIMIT:
            raise LaunchContractError("extent", "runtime numel exceeds physical grid")
        return (
            tuple(layouts),
            n,
            tuple(expected),
            tuple(storage_spans),
            tuple(span_elems_list),
            evaluate(artifact.launch.grid, scalars),
            tuple(span_bytes_list),
            tuple(views),
        )

    def _eval_info_scalars(self, packed_scalars):
        if not self._info_rules:
            return ()
        if self._info_direct_slots is not None:
            return tuple(packed_scalars[i] for i in self._info_direct_slots)
        try:
            return tuple(evaluate(r, packed_scalars) for r in self._info_rules)
        except RuleDomainError as error:
            raise LaunchContractError("extent", str(error)) from error

    def _validate_core(self, scalars, tensors):
        if len(tensors) != self._num_tensors or len(scalars) != self._num_scalars:
            raise LaunchContractError("arguments", "runtime argument count")
        if self._num_scalars == 0:
            packed = ()
        else:
            try:
                packed = validation.pack_scalars(
                    scalars, self._float, self._positive, check_domain=True
                )
            except (TypeError, ValueError, OverflowError) as error:
                raise LaunchContractError(
                    "scalar", f"runtime scalar: {error}"
                ) from error
        (
            layouts,
            n,
            expected,
            storage_spans,
            span_elems_tuple,
            grid,
            span_bytes_tuple,
            views_tuple,
        ) = self._layout(packed)
        info = self._eval_info_scalars(packed)
        if expected:
            for buffer, numel, message in expected:
                if tensors[buffer].numel() != numel:
                    raise LaunchContractError("extent", message)
        target_device = self.device
        storage_pointers = []
        pointers = []
        avail_elems_list = []
        for tensor, (
            size,
            stride,
            _offset,
            _s_elems,
            s_bytes,
            dtype,
            elem_size,
            layout_error,
            alignment,
        ) in zip(tensors, layouts, strict=True):
            if tensor.device != target_device:
                raise LaunchContractError(
                    "device",
                    f"runtime tensor on {tensor.device}, kernel loaded on {target_device}",
                )
            if tensor.is_neg() or tensor.is_conj():
                raise LaunchContractError(
                    "layout",
                    "runtime tensor cannot be a lazy neg or conj view",
                )
            if tensor.dtype != dtype:
                raise LaunchContractError(
                    "dtype",
                    f"runtime tensor dtype {tensor.dtype}, contract declares {dtype}",
                )
            if tensor.shape != size or (
                tensor.stride() != stride
                and not validation.layout_matches(
                    tensor.shape, tensor.stride(), size, stride
                )
            ):
                raise LaunchContractError(
                    "layout",
                    f"runtime tensor layout {tuple(tensor.shape)}/{tuple(tensor.stride())}"
                    f" differs from the guard {size}/{stride}",
                )
            storage = tensor.untyped_storage()
            available_bytes = storage.nbytes() - tensor.storage_offset() * elem_size
            if layout_error is not None:
                raise LaunchContractError("layout", layout_error)
            if s_bytes > available_bytes:
                raise LaunchContractError(
                    "layout", "direct layout exceeds original storage"
                )
            ptr = tensor.data_ptr()
            if alignment > 1 and (ptr % alignment):
                raise LaunchContractError(
                    "layout",
                    f"runtime tensor pointer is misaligned (requires {alignment}-byte alignment)",
                )
            storage_pointers.append(storage.data_ptr())
            pointers.append(ptr)
            avail_elems_list.append(max(0, available_bytes // elem_size))
        if storage_spans:
            for buf_idx, declared, message in storage_spans:
                if declared > avail_elems_list[buf_idx]:
                    raise LaunchContractError("extent", message)
        # Unified stronger aliasing contract: an output never shares storage
        # with an input, and two non-empty outputs sharing storage must access
        # provably disjoint byte sets. Empty outputs / empty grids write nothing.
        if n and (
            validation.check_output_aliasing(
                storage_pointers,
                pointers,
                span_bytes_tuple,
                self._outputs,
                self._outputs_set,
                views=views_tuple,
            )
            is not None
        ):
            raise LaunchContractError("alias", "output must be disjoint")
        return (
            packed,
            (span_elems_tuple, info),
            n,
            tuple(pointers),
            span_bytes_tuple,
            grid,
        )

    def _validate(self, scalars, tensors):
        _packed, key, n, pointers, _span_bytes, grid = self._validate_core(
            scalars, tensors
        )
        return key, n, pointers, grid

    def _validate_bridge(self, scalars, tensors):
        """Unified validation returning ``(packed_scalars, n, pointers, span_bytes)``
        so bridged wrappers do not re-validate tensors a second time."""
        packed, _key, n, pointers, span_bytes, _grid = self._validate_core(
            scalars, tensors
        )
        return packed, n, pointers, span_bytes

    def _call_slow(self, scalars, *tensors, record_stream=None):
        fast_version = self._fast_version
        dev_idx = self._device_index
        prev = torch._C._cuda_getDevice()
        bound = _tls_bound_devices()
        if prev != dev_idx or dev_idx not in bound:
            torch._C._cuda_setDevice(dev_idx)
            bound.add(dev_idx)
        try:
            capturing = torch._C._cuda_isCurrentStreamCapturing()
            packed, key, n, pointers, _span_bytes, grid = self._validate_core(
                scalars, tensors
            )
            if self.launch_check is not None:
                self.launch_check(scalars, tensors)
            result = self._enqueue(
                tensors,
                key,
                pointers,
                grid,
                record_stream=record_stream,
                capturing=capturing,
            )
            if n:
                self._launch_counter.inc()
            if trace.enabled():
                _, raw_stream = _tls_current_stream(dev_idx)
                trace.record(
                    {
                        "event": "launch",
                        "entrypoint": self.artifact.entry,
                        "grid": [grid, 1, 1],
                        "block": list(self.artifact.launch.block),
                        "stream": raw_stream,
                        "pointers": list(pointers),
                    }
                )
            elif (
                not capturing
                and record_stream is None
                and not self._for_batch_tid
                and self._fast_enabled
                and not self._external_launch_check
                and n
                and grid
            ):
                entry = self._metadata_snap.get(key)
                if entry is not None and entry.complete:
                    built = self._build_native_contract(packed, entry)
                    if built is not None:
                        key_vals = tuple(packed[i] for i in self._fast_key_slots)
                        align_key = tuple(ALIGN_CLASS[p & 15] for p in pointers)
                        (
                            logical_n,
                            specs,
                            handle_val,
                            launch_ptr,
                            grid_val,
                            block_val,
                            shared_val,
                            meta_tensor,
                            rec_default,
                        ) = built
                        self._fast_register_native(
                            fast_version,
                            0,
                            logical_n,
                            key_vals,
                            align_key,
                            specs,
                            handle_val,
                            launch_ptr,
                            grid_val,
                            block_val,
                            shared_val,
                            meta_tensor,
                            rec_default,
                            0,
                            None,
                        )
            return result
        finally:
            if prev != dev_idx:
                torch._C._cuda_maybeExchangeDevice(prev)

    def _info_entry(self, key):
        """Immutable metadata entry per (spans, info scalars); bounded FIFO cache
        with lock-free reads on hit."""
        entry = self._metadata_snap.get(key)
        if entry is not None:
            return entry
        with self._lock:
            entry = self._metadata.get(key)
            if entry is not None:
                return entry
            if _capturing(self._device_index):
                raise RuntimeError("prepare metadata before capture")
            words = native.metadata_words(*key)
            if len(words) != self.artifact.metadata_words:
                raise RuntimeError("InfoBuilder metadata ABI mismatch")
            with _use_metadata_pool(self._device_index):
                tensor = torch.tensor(words, dtype=torch.uint64, device=self.device)
            ready = torch.cuda.Event()
            stream, _ = _tls_current_stream(self._device_index)
            ready.record(stream)
            entry = _MetadataEntry(tensor, ready)
            if len(self._metadata) >= MAX_METADATA_CACHE:
                oldest = self._metadata_order.popleft()
                self._metadata.pop(oldest, None)
            self._metadata[key] = entry
            self._metadata_order.append(key)
            self._metadata_snap = dict(self._metadata)
            return entry

    def _info(self, key):
        entry = self._info_entry(key)
        return entry.tensor, entry.ready

    def _enqueue(
        self, tensors, key, pointers, grid, *, record_stream=None, capturing=False
    ):
        if self.native is None:
            raise RuntimeError("contract-only LoadedKernel cannot be launched")
        stream, raw_stream = _tls_current_stream(self._device_index)
        error = _tls_error_buf()
        if capturing:
            if grid == 0:
                return tensors[-1]
            # Inside CUDA graph capture, allocate metadata from the active
            # capture's private memory pool and populate it via parameter-only
            # kernel writes (never cache in _metadata, never touch host memory,
            # external events, or record_stream).
            words = native.metadata_words_array(*key)
            if len(words) != self.artifact.metadata_words:
                raise RuntimeError("InfoBuilder metadata ABI mismatch")
            meta = torch.empty(len(words), dtype=torch.uint64, device=self.device)
            if self.native.cuda_ptx_write_words(
                meta.data_ptr(), words, len(words), raw_stream, error, len(error)
            ):
                raise RuntimeError(error.value.decode())
            args = self._pointer_type(*pointers, meta.data_ptr())
            if self.native.cuda_ptx_launch(
                self.handle,
                args,
                len(args),
                grid,
                self._dimensions,
                self._shared,
                1,
                raw_stream,
                error,
                len(error),
            ):
                raise RuntimeError(error.value.decode())
            return tensors[-1]
        entry = self._info_entry(key)
        # Completion is a property of immutable metadata, not a stream ID.
        if not entry.complete:
            if entry.ready.query():
                entry.complete = True
            else:
                stream.wait_event(entry.ready)
        if RECORD_STREAM if record_stream is None else record_stream:
            for tensor in tensors:
                tensor.record_stream(stream)
        # Internally owned metadata is always recorded so it survives both
        # LoadedKernel destruction and FIFO metadata cache eviction while GPU
        # work referencing it is queued.
        entry.tensor.record_stream(stream)
        args = self._pointer_type(*pointers, entry.data_ptr)
        if self._for_batch_tid and self._for_batch_tid == threading.get_ident():
            # Kept alive explicitly for prepared timing on the owning thread only.
            self._prepared = (tensors, entry.tensor, args, grid, stream)
        if self.native.cuda_ptx_launch(
            self.handle,
            args,
            len(args),
            grid,
            self._dimensions,
            self._shared,
            1,
            raw_stream,
            error,
            len(error),
        ):
            raise RuntimeError(error.value.decode())
        return tensors[-1]

    @contextmanager
    def prepared(self, scalars, *tensors):
        """Offline timing scope; ordinary launches retain no user tensor refs."""
        if self.native is None:
            raise RuntimeError("contract-only LoadedKernel cannot be launched")
        if not self.artifact.repeatable:
            raise ValueError("prepared repeated launch only permits pure kernels")
        with self._lock, torch.cuda.device(self.device):
            if torch._C._cuda_isCurrentStreamCapturing():
                raise RuntimeError(
                    "prepared timing scope is unsupported during CUDA graph capture"
                )
            if self._in_prepared:
                raise ValueError("nested prepared timing scope")
            self._in_prepared = True
            self._fast_bypass_enter()
            self._for_batch_tid = threading.get_ident()
            try:
                try:
                    self(scalars, *tensors)
                finally:
                    self._for_batch_tid = 0
                    self._fast_bypass_exit()
                yield self
            finally:
                self._in_prepared = False
                self._prepared = None

    def batch(self, repeat=1):
        if self.native is None:
            raise RuntimeError("contract-only LoadedKernel cannot be launched")
        if not self.artifact.repeatable:
            raise ValueError("prepared repeated launch only permits pure kernels")
        if _capturing(self.device):
            raise RuntimeError(
                "prepared batch launch is unsupported during CUDA graph capture"
            )
        if not isinstance(repeat, int) or not 1 <= repeat <= 10000:
            raise ValueError("invalid prepared batch repeat")
        if self._prepared is None:
            raise ValueError("prepare with a validated launch first")
        _tensors, _info, args, grid, stream = self._prepared
        if torch.cuda.current_stream(self.device).cuda_stream != stream.cuda_stream:
            raise ValueError("prepare again after changing current stream")
        error = _tls_error_buf()
        if self.native.cuda_ptx_launch(
            self.handle,
            args,
            len(args),
            grid,
            self._dimensions,
            self._shared,
            repeat,
            stream.cuda_stream,
            error,
            len(error),
        ):
            raise RuntimeError(error.value.decode())
