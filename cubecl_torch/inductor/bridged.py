"""Bridged plans: CubeK's reduce through the runtime bridge, behind the call
interface of a compiled plan (torch-runtime-bridge design decision 8).

A bridged kernel compiles nothing of ours: CubeK builds and compiles its own
kernel in this process on first launch for a shape. Its launch contract
(argument count, scalars, dtypes, layouts, storage spans, output aliasing) is
the frozen plan's for the same descriptor, so a launch is refused exactly where
that plan's would be. Legality (``legality.cubek_reason`` /
``legality.fused_reduce_reason``) proved the body; each launch identifies its
CubeK routine strictly by its opaque ``plan.candidate`` name.
"""

import copy
import ctypes as C
import json
import threading
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE, PhysicalCandidate
from cubecl_torch.inductor import legality
from cubecl_torch.runtime import bridge, dtypes, fast_dispatch, rules, trace, validation
from cubecl_torch.runtime.bridge import ffi as _bridge_ffi
from cubecl_torch.runtime.launch import LaunchContractError, _capturing
from cubecl_torch.runtime.validation import ALIGN_CLASS

MAX_BRIDGED_CACHE = 256
_NARROW_MAX_BYTES = 1 << 32
_BRIDGE_LAUNCH_PTRS = None
_ORIG_LAUNCH_PREPARED_RAW = bridge._launch_prepared_raw
_ORIG_LAUNCH_PREPARED_SCAN = bridge._launch_prepared_scan_validated
_ORIG_LAUNCH_PREPARED_SORT = bridge._launch_prepared_sort_validated


def _bridge_launch_ptrs():
    """Lazily resolve C function pointers for direct bridged prepared launches."""
    global _BRIDGE_LAUNCH_PTRS
    if _BRIDGE_LAUNCH_PTRS is None:
        lib = _bridge_ffi._LIBRARY or _bridge_ffi.library()
        _BRIDGE_LAUNCH_PTRS = (
            int(C.cast(lib.bridge_launch_prepared, C.c_void_p).value),
            int(C.cast(lib.bridge_launch_prepared_scan, C.c_void_p).value),
            int(C.cast(lib.bridge_launch_prepared_sort, C.c_void_p).value),
            int(C.cast(lib.bridge_last_error, C.c_void_p).value),
        )
    return _BRIDGE_LAUNCH_PTRS


def _ptr_align_tuple(ptrs):
    """Complete 5-class pointer alignment tuple ({1, 2, 4, 8, 16} per tensor)."""
    return tuple(16 if not p else (lsb if (lsb := p & -p) < 16 else 16) for p in ptrs)


def _narrow_mask(span_bytes):
    return tuple(b <= _NARROW_MAX_BYTES for b in span_bytes)


class BridgedKernel(fast_dispatch.FastDispatchBase):
    """``LoadedKernel``'s interface over ``bridge.sum_rows_unchecked``.

    ``contract`` is the frozen plan's ``LoadedKernel`` for the same descriptor:
    each launch is validated by it, and its resources describe the device.
    ``artifact.entry`` names the CUDA kernel CubeK launches for the shape last
    prepared, for the benchmarker's CUPTI events.
    """

    def __init__(self, semantic, plan, contract, numerics):
        self.contract = contract
        self.device = contract.device
        self._device_index = contract._device_index
        self.resources = contract.resources
        self.attributes = {}
        ops = semantic["ops"]
        self._input = next(op["buffer"] for op in ops if op["op"] == "load")
        self._output = next(op["buffer"] for op in ops if op["op"] == "store")
        self._acc_dtype = next(
            op["accumulator_dtype"] for op in ops if op["op"] == "reduction"
        )
        self._semantic = semantic
        self._geom_slots = validation.geometry_scalar_slots(semantic)
        self._rows = {}
        self._rows_order = deque()
        self._rows_snap = {}
        self._resolved = {}
        self._resolved_order = deque()
        self._resolved_snap = {}
        self._outer = semantic["outer"]
        self._extent = semantic["reduction_extent"]
        self._static_rows = (
            self._outer["value"] if self._outer.get("op") == "constant" else None
        )
        self._static_cols = (
            self._extent["value"] if self._extent.get("op") == "constant" else None
        )
        self._options = {
            # Inductor writes static sizes as literals: so does CubeCL, given
            # the layout.
            "static_sizes": all(
                semantic[k]["op"] == "constant" for k in ("outer", "reduction_extent")
            ),
            "acc_dtype": self._acc_dtype,
            "contraction": numerics.fp_contract,
            "exact_division": numerics.exact_division,
        }
        self._candidate = plan.candidate
        self._cand_bytes = self._candidate.encode()
        self.artifact = SimpleNamespace(entry=None, repeatable=True)
        self._entries = {}
        self._entries_order = deque()
        self._prepared = None
        self._prepared_handles = bridge._PreparedHandleCache(
            self._device_index, MAX_BRIDGED_CACHE
        )
        self._lock = threading.RLock()
        self._launch_counter = validation.ShardedCounter()
        self._init_fast_bridged(contract.launch_check)

    def _init_fast_bridged(self, launch_check):
        self._launch_check_fn = None
        self._external_launch_check = False
        self._fast_version = 0
        self._fast_key_slots = tuple(
            sorted(set(self._geom_slots) | set(self.contract._geom_slots))
        )
        self._fast_enabled = bool(
            self._fast_init(
                self._device_index,
                self.contract._num_tensors,
                self.contract._num_scalars,
                self._fast_key_slots,
                self.contract._float,
                self.contract._positive,
                self._fast_key_slots,
            )
        )
        self.launch_check = launch_check

    @property
    def launch_check(self):
        return self._launch_check_fn

    @launch_check.setter
    def launch_check(self, hook):
        with self._lock:
            is_ext = hook is not None
            if is_ext != self._external_launch_check:
                if is_ext:
                    self._fast_bypass_enter()
                else:
                    self._fast_bypass_exit()
                self._external_launch_check = is_ext
            if is_ext or hook is not self._launch_check_fn:
                self._fast_version += 1
                self._fast_invalidate(self._fast_version)
            self._launch_check_fn = hook

    @property
    def launch_count(self):
        return self._launch_counter.value + self._fast_launch_count()

    def geometry(self, scalars):
        return self.contract.geometry(scalars)

    def _resolve_candidate(self, tensors, rows, cols):
        """Resolves the concrete CubeK opaque candidate name for this launch.

        Static bridged plans carry their concrete candidate name directly.
        Dynamic bridged plans (``CUBEK_RULE``) query CubeK's own ``select.rs``
        rule for the actual runtime ``(rows, cols)`` via the snapshot-cached
        ``bridge.reduce_candidates`` so different dynamic shapes never share a
        stale geometry-specific routine.
        """
        if self._candidate != CUBEK_RULE:
            return self._candidate, self._cand_bytes
        inp = tensors[self._input]
        out = tensors[self._output]
        key = (self._device_index, rows, cols, inp.dtype, self._acc_dtype, out.dtype)
        cached = self._resolved_snap.get(key)
        if cached is None:
            info = bridge.reduce_candidates(
                self._device_index,
                (rows, cols),
                (cols, 1),
                (rows, 1),
                (1, 1),
                1,
                inp.dtype,
                self._acc_dtype,
                out.dtype,
                has_epilogue=False,
            )
            cname = info.get("cubek_selected")
            if cname is not None:
                entry = next(
                    (c for c in info["candidates"] if c["name"] == cname), None
                )
                if entry is None or not entry["applicable"] or entry["is_atomic"]:
                    cname = None
            cached = (cname, cname.encode() if cname is not None else b"")
            with self._lock:
                existing = self._resolved.get(key)
                if existing is not None:
                    cached = existing
                else:
                    if len(self._resolved) >= MAX_BRIDGED_CACHE:
                        oldest = self._resolved_order.popleft()
                        self._resolved.pop(oldest, None)
                    self._resolved[key] = cached
                    self._resolved_order.append(key)
                    self._resolved_snap = dict(self._resolved)
        return cached

    def _launch_validated(
        self, packed, tensors, ptrs, span_bytes, *, record_stream=None
    ):
        rows = (
            self._static_rows
            if self._static_rows is not None
            else evaluate(self._outer, packed)
        )
        if rows:
            cols = (
                self._static_cols
                if self._static_cols is not None
                else evaluate(self._extent, packed)
            )
            cname, cand_bytes = self._resolve_candidate(tensors, rows, cols)
            if cname is None:
                raise bridge.BridgeError(
                    f"no qualified non-atomic CubeK candidate for ({rows}, {cols})"
                )
            inp = tensors[self._input]
            out = tensors[self._output]
            in_ptr = ptrs[self._input]
            out_ptr = ptrs[self._output]
            in_bytes = rows * cols * inp.element_size()
            out_bytes = rows * out.element_size()
            prep_key = (
                rows,
                cols,
                inp.dtype,
                self._acc_dtype,
                out.dtype,
                cname,
                in_bytes <= _NARROW_MAX_BYTES,
                out_bytes <= _NARROW_MAX_BYTES,
            )
            launch_tensors = (inp, out)
            launch_ptrs = (in_ptr, out_ptr)
            launch_spans = (in_bytes, out_bytes)
            cached = self._prepared_handles.get(prep_key)
            if cached is not None:
                hid, (req_ws, ws_bytes) = cached
                if bridge._launch_prepared_raw(
                    self._device_index,
                    hid,
                    launch_tensors,
                    launch_ptrs,
                    launch_spans,
                    req_ws=req_ws,
                    ws_bytes=ws_bytes,
                    record_stream=record_stream,
                ):
                    return rows
                # Pre-enqueue STALE_HANDLE_ERROR only: invalidate and retry once.
                self._prepared_handles.invalidate(prep_key, hid)
            hid, ws_meta = bridge._prepare_reduce_raw(
                self._device_index,
                inp,
                out,
                (rows, cols),
                (cols, 1),
                (rows, 1),
                (1, 1),
                1,
                cname,
                input_bytes=in_bytes,
                output_bytes=out_bytes,
                in_ptr=in_ptr,
                out_ptr=out_ptr,
                cand_bytes=cand_bytes,
                **self._options,
            )
            hid, (req_ws, ws_bytes) = self._prepared_handles.put_if_absent(
                prep_key, hid, ws_meta
            )
            if not bridge._launch_prepared_raw(
                self._device_index,
                hid,
                launch_tensors,
                launch_ptrs,
                launch_spans,
                req_ws=req_ws,
                ws_bytes=ws_bytes,
                record_stream=record_stream,
            ):
                self._prepared_handles.invalidate(prep_key, hid)
                raise bridge.BridgeError(
                    "prepared reduce handle evicted immediately before launch"
                )
        return rows

    def _launch(self, scalars, tensors):
        packed = self.contract.slots(scalars)
        ptrs = tuple(t.data_ptr() for t in tensors)
        span_bytes = tuple(validation.tensor_span_bytes(t) for t in tensors)
        return self._launch_validated(packed, tensors, ptrs, span_bytes)

    def _check_validated(self, packed, tensors, ptrs):
        """The runtime facts legality proved for the tuner's class."""
        if (
            ptrs[self._input] % bridge.ALIGNMENT
            or ptrs[self._output] % bridge.ALIGNMENT
        ):
            raise LaunchContractError(
                "layout", "bridged rows and output must be 16-byte aligned"
            )
        geom_key = (
            tuple(packed[i] for i in self._geom_slots) if self._geom_slots else ()
        )
        ok = self._rows_snap.get(geom_key)
        if ok is None:
            ok = legality.bridged_rows(self._semantic, packed)
            with self._lock:
                existing = self._rows.get(geom_key)
                if existing is not None:
                    ok = existing
                else:
                    if len(self._rows) >= MAX_BRIDGED_CACHE:
                        oldest = self._rows_order.popleft()
                        self._rows.pop(oldest, None)
                    self._rows[geom_key] = ok
                    self._rows_order.append(geom_key)
                    self._rows_snap = dict(self._rows)
        if not ok:
            raise LaunchContractError(
                "layout", "bridged rows must be contiguous and non-empty"
            )

    def _check(self, scalars, tensors):
        packed = self.contract.slots(scalars)
        ptrs = tuple(t.data_ptr() for t in tensors)
        self._check_validated(packed, tensors, ptrs)

    def _fast_bridged_spec(self, packed, tensors, ptrs, span_bytes):
        """Return ``(handle_id, launch_indices, launch_spans, pass_scalars,
        extra_req_aligns)`` for immutable fast-dispatch registration, or ``None``
        when workspace-bearing (F03) or otherwise ineligible."""
        rows = (
            self._static_rows
            if self._static_rows is not None
            else evaluate(self._outer, packed)
        )
        if not rows:
            return None
        cols = (
            self._static_cols
            if self._static_cols is not None
            else evaluate(self._extent, packed)
        )
        cname, _ = self._resolve_candidate(tensors, rows, cols)
        if cname is None:
            return None
        inp = tensors[self._input]
        out = tensors[self._output]
        in_bytes = rows * cols * inp.element_size()
        out_bytes = rows * out.element_size()
        prep_key = (
            rows,
            cols,
            inp.dtype,
            self._acc_dtype,
            out.dtype,
            cname,
            in_bytes <= _NARROW_MAX_BYTES,
            out_bytes <= _NARROW_MAX_BYTES,
        )
        cached = self._prepared_handles.get(prep_key)
        if cached is None:
            return None
        hid, (req_ws, _ws_bytes) = cached
        if req_ws:
            return None  # F03: conservatively delegate per-launch workspace paths
        req_aligns = [1] * self.contract._num_tensors
        req_aligns[self._input] = bridge.ALIGNMENT
        req_aligns[self._output] = bridge.ALIGNMENT
        return (
            int(hid),
            (self._input, self._output),
            (int(in_bytes), int(out_bytes)),
            False,
            tuple(req_aligns),
        )

    def _build_bridged_fast_contract(self, packed, tensors, ptrs, span_bytes):
        if (
            not self._fast_enabled
            or self._external_launch_check
            or bridge._launch_prepared_raw is not _ORIG_LAUNCH_PREPARED_RAW
        ):
            return None
        spec = self._fast_bridged_spec(packed, tensors, ptrs, span_bytes)
        if spec is None:
            return None
        hid, launch_indices, launch_spans, pass_scalars, extra_req_aligns = spec
        built = self.contract._build_tensor_specs(
            packed, extra_req_aligns=extra_req_aligns
        )
        if built is None:
            return None
        logical_n, _grid, tensor_specs, _ = built
        launch_ptr, _scan_ptr, _sort_ptr, err_ptr = _bridge_launch_ptrs()
        return (
            logical_n,
            tensor_specs,
            hid,
            launch_ptr,
            err_ptr,
            bridge.BridgeError,
            launch_indices,
            launch_spans,
            1 if pass_scalars else 0,
            1 if bridge.RECORD_STREAM else 0,
        )

    def _call_slow(self, scalars, *tensors, record_stream=None):
        fast_version = self._fast_version
        packed, _n, ptrs, span_bytes = self.contract._validate_bridge(scalars, tensors)
        self._check_validated(packed, tensors, ptrs)
        if self.launch_check is not None:
            self.launch_check(scalars, tensors)
        launched = self._launch_validated(
            packed, tensors, ptrs, span_bytes, record_stream=record_stream
        )
        if launched:
            self._launch_counter.inc()
            if (
                record_stream is None
                and self._fast_enabled
                and not self._external_launch_check
                and not trace.enabled()
                and not _capturing(self.device)
            ):
                built = self._build_bridged_fast_contract(
                    packed, tensors, ptrs, span_bytes
                )
                if built is not None:
                    key_vals = tuple(packed[i] for i in self._fast_key_slots)
                    align_key = tuple(ALIGN_CLASS[p & 15] for p in ptrs)
                    (
                        logical_n,
                        tensor_specs,
                        hid,
                        launch_ptr,
                        err_ptr,
                        err_cls,
                        launch_indices,
                        launch_spans,
                        pass_scalars,
                        rec_default,
                    ) = built
                    self._fast_register_bridged(
                        fast_version,
                        0,
                        logical_n,
                        key_vals,
                        align_key,
                        tensor_specs,
                        hid,
                        launch_ptr,
                        err_ptr,
                        err_cls,
                        launch_indices,
                        launch_spans,
                        pass_scalars,
                        rec_default,
                        0,
                        None,
                    )
        return tensors[-1]

    def _entry(self, scalars, tensors):
        """The CUDA kernel CubeK launches for this shape, from one profiled
        launch (filtering to entries observed compiling by CubeCL so workspace
        arrival-counter memsets are excluded)."""
        key = tuple(scalars)
        with self._lock:
            if key not in self._entries:
                from cubecl_torch.inductor.timing import profile_scoped_cuda_events

                device_index = self._device_index
                scoped_events = profile_scoped_cuda_events(
                    device_index,
                    lambda: self(scalars, *tensors),
                    scope_name="__cubecl_entry__",
                    sync_before=True,
                    sync_inside=True,
                )
                cuda_events = {e.name() for e in scoped_events}
                observed = {
                    name
                    for name in cuda_events
                    if bridge.compiled_kernel(device_index, name) is not None
                }
                names = observed or cuda_events
                if len(names) != 1:
                    raise RuntimeError(
                        f"bridged launch expected one CUDA kernel, observed {sorted(names)}"
                    )
                if len(self._entries) >= MAX_BRIDGED_CACHE:
                    oldest = self._entries_order.popleft()
                    self._entries.pop(oldest, None)
                self._entries[key] = names.pop()
                self._entries_order.append(key)
            return self._entries[key]

    @contextmanager
    def prepared(self, scalars, *tensors):
        """Offline timing scope; ordinary launches retain no user tensor refs."""
        with self._lock, torch.cuda.device(self.device):
            if self._prepared is not None:
                raise ValueError("nested prepared timing scope")
            self._fast_bypass_enter()
            try:
                packed, _n, ptrs, span_bytes = self.contract._validate_bridge(
                    scalars, tensors
                )
                self._check_validated(packed, tensors, ptrs)
                if self.launch_check is not None:
                    self.launch_check(scalars, tensors)
                if self._launch_validated(packed, tensors, ptrs, span_bytes):
                    self._launch_counter.inc()
                self.artifact.entry = self._entry(scalars, tensors)
                self._prepared = (packed, tensors, ptrs, span_bytes)
                try:
                    yield self
                finally:
                    self._prepared = None
            finally:
                self._fast_bypass_exit()

    def observed(self):
        """The CUDA source and PTX of each kernel this kernel's prepared shapes
        launched, as NVRTC took and returned them (``bridge.compiled_kernel``),
        in entry order: the files a compiled plan's directory would hold."""
        device = self._device_index
        with self._lock:
            entry_names = sorted(set(self._entries.values()))
        kernels = []
        for entry in entry_names:
            kernel = bridge.compiled_kernel(device, entry)
            if kernel is None:
                raise RuntimeError(f"bridged kernel {entry} was not observed compiling")
            kernels.append(kernel)
        return {
            "kernel.cu": b"".join(source for source, _ in kernels),
            "kernel.ptx": b"".join(ptx for _, ptx in kernels),
        }

    def batch(self, repeat=1):
        if not isinstance(repeat, int) or not 1 <= repeat <= 10000:
            raise ValueError("invalid prepared batch repeat")
        if self._prepared is None:
            raise ValueError("prepare with a validated launch first")
        packed, tensors, ptrs, span_bytes = self._prepared
        for _ in range(repeat):
            self._launch_validated(packed, tensors, ptrs, span_bytes)


class BridgedCompiled:
    """A bridged plan in ``CompiledKernel``'s place: there is no artifact
    directory, since nothing of ours is compiled."""

    def __init__(self, semantic, plan, contract, *, numerics):
        self.plan = plan
        self.semantic = semantic
        self.directory = None
        self.cache_hit = True
        self.kernel = BridgedKernel(semantic, plan, contract, numerics)
        self.entrypoint = None
        self.load_compile_ms = 0.0

    def __call__(self, scalars, *tensors, record_stream=None):
        return self.kernel(scalars, *tensors, record_stream=record_stream)


class FusedKernel(BridgedKernel):
    """``LoadedKernel``'s interface over ``bridge.fused_reduce``: the kernel's
    recorded body inside CubeK's reduce via ``TileOperand`` +
    ``DestinationLaunch``, launched by opaque ``plan.candidate`` name over the
    operand layout legality agreed."""

    def __init__(self, semantic, plan, layouts, contract, numerics):
        from cubecl_torch.inductor.legality import fused_operand

        self.contract = contract
        self.device = contract.device
        self._device_index = contract._device_index
        self.resources = contract.resources
        self.attributes = {}
        self._semantic = semantic
        self._geom_slots = validation.geometry_scalar_slots(semantic, layouts)
        self._outer = semantic["outer"]
        self._static_rows = (
            self._outer["value"] if self._outer.get("op") == "constant" else None
        )
        self._layout, reason = fused_operand(semantic, layouts)
        if reason is not None:
            raise ValueError(reason)
        self._candidate = plan.candidate
        declared = tuple(b["dtype"] for b in semantic["buffers"])
        sem_json = json.dumps(semantic, sort_keys=True, separators=(",", ":"))
        lay_json = json.dumps(self._layout, sort_keys=True, separators=(",", ":"))
        self._sem_json = sem_json
        self._lay_json = lay_json
        self._sem_bytes = sem_json.encode()
        self._lay_bytes = lay_json.encode()
        self._cand_bytes = self._candidate.encode()
        self._prepared_bridge = (
            declared,
            sem_json,
            lay_json,
            self._sem_bytes,
            self._lay_bytes,
            self._cand_bytes,
        )
        self._numerics = {
            "contraction": numerics.fp_contract,
            "exact_division": numerics.exact_division,
        }
        self.artifact = SimpleNamespace(entry=None, repeatable=True)
        self._entries = {}
        self._entries_order = deque()
        self._prepared = None
        self._prepared_handles = bridge._PreparedHandleCache(
            self._device_index, MAX_BRIDGED_CACHE
        )
        self._lock = threading.RLock()
        self._launch_counter = validation.ShardedCounter()
        self._init_fast_bridged(contract.launch_check)

    def _fast_bridged_spec(self, packed, tensors, ptrs, span_bytes):
        rows = (
            self._static_rows
            if self._static_rows is not None
            else evaluate(self._outer, packed)
        )
        if not rows:
            return None
        prep_key = _narrow_mask(span_bytes)
        cached = self._prepared_handles.get(prep_key)
        if cached is None:
            return None
        hid, (req_ws, _ws_bytes) = cached
        if req_ws:
            return None  # F03: conservatively delegate per-launch workspace paths
        return (
            int(hid),
            tuple(range(len(ptrs))),
            tuple(int(b) for b in span_bytes),
            False,
            None,
        )

    def _launch_validated(
        self, packed, tensors, ptrs, span_bytes, *, record_stream=None
    ):
        rows = (
            self._static_rows
            if self._static_rows is not None
            else evaluate(self._outer, packed)
        )
        if rows:
            prep_key = _narrow_mask(span_bytes)
            cached = self._prepared_handles.get(prep_key)
            if cached is not None:
                hid, (req_ws, ws_bytes) = cached
                if bridge._launch_prepared_raw(
                    self._device_index,
                    hid,
                    tensors,
                    ptrs,
                    span_bytes,
                    req_ws=req_ws,
                    ws_bytes=ws_bytes,
                    record_stream=record_stream,
                ):
                    return rows
                self._prepared_handles.invalidate(prep_key, hid)
            hid, ws_meta = bridge._prepare_fused_reduce_raw(
                self._device_index,
                self._sem_json,
                self._lay_json,
                self._sem_bytes,
                self._lay_bytes,
                self._cand_bytes,
                ptrs,
                span_bytes,
                self._candidate,
                **self._numerics,
            )
            hid, (req_ws, ws_bytes) = self._prepared_handles.put_if_absent(
                prep_key, hid, ws_meta
            )
            if not bridge._launch_prepared_raw(
                self._device_index,
                hid,
                tensors,
                ptrs,
                span_bytes,
                req_ws=req_ws,
                ws_bytes=ws_bytes,
                record_stream=record_stream,
            ):
                self._prepared_handles.invalidate(prep_key, hid)
                raise bridge.BridgeError(
                    "prepared fused reduce handle evicted immediately before launch"
                )
        return rows

    def _check_validated(self, packed, tensors, ptrs):
        """The replay reads every buffer through its recorded indices: the
        contract's unified validation is the whole launch fact."""


class FusedCompiled(BridgedCompiled):
    """A fused plan in ``CompiledKernel``'s place."""

    def __init__(self, semantic, plan, layouts, contract, *, numerics):
        self.plan = plan
        self.semantic = semantic
        self.directory = None
        self.cache_hit = True
        self.kernel = FusedKernel(semantic, plan, layouts, contract, numerics)
        self.entrypoint = None
        self.load_compile_ms = 0.0


class ComposedKernel(BridgedKernel):
    """``LoadedKernel``'s interface over ``bridge._composed_reduce_launch_validated``:
    a generalized multi-barrier schema-3 reduction (``K >= 1`` barriers,
    ``M_k >= 1`` parallel scalar reductions per barrier, optional outer-only or
    dual-scope outputs) executed through CubeK's ``ComposeCandidate`` seam by
    opaque ``plan.candidate`` name (or ``CUBEK_RULE`` for dynamic-shape
    descriptors).

    Every call validates once against ``self.contract._validate_bridge(scalars, tensors)``
    plus effect and logical-vs-physical domain checks (preserving strict scalar
    packing, storage bounds, device, dtype, layout, byte-interval output
    aliasing, and domain contracts) before launching.
    """

    def __init__(self, semantic, plan, layouts, contract, numerics):
        effects = semantic.get("effects") or {}
        if effects.get("rng") or effects.get("mutation"):
            raise ValueError("composed_reduce_launch refuses rng or mutation effects")

        self.contract = contract
        self.device = contract.device
        self._device_index = contract._device_index
        self.resources = contract.resources
        self.attributes = {}
        self._semantic = semantic
        self._outer = semantic["outer"]
        self._raw_layouts = layouts or {}
        self._candidate = plan.candidate
        self._num_scalars = len(semantic.get("scalars") or ())
        self._geom_slots = validation.geometry_scalar_slots(semantic, self._raw_layouts)
        # Keep CubeCL static_sizes flag identical to prior codegen contract.
        self._static = all(
            semantic[k]["op"] == "constant" for k in ("outer", "reduction_extent")
        ) and not semantic.get("scalars")
        self._sem_json = json.dumps(semantic, sort_keys=True, separators=(",", ":"))
        self._sem_bytes = self._sem_json.encode()
        self._cand_bytes = self._candidate.encode()
        if not self._geom_slots:
            zero_scalars = (0,) * self._num_scalars
            self._static_layout, reason = legality.composed_operand(
                semantic, self._raw_layouts, zero_scalars
            )
            if reason is not None:
                raise ValueError(reason)
            domain_err = validation.validate_composed_domain(
                semantic, self._static_layout, zero_scalars
            )
            if domain_err is not None:
                raise ValueError(domain_err)
            self._static_rows = evaluate(self._outer, zero_scalars)
            self._static_lay_json = json.dumps(
                self._static_layout, sort_keys=True, separators=(",", ":")
            )
            self._static_lay_bytes = self._static_lay_json.encode()
            self._layout = self._static_layout
            self._prepared_bridge = (
                self._sem_bytes,
                self._static_lay_bytes,
                self._cand_bytes,
            )
        else:
            self._static_layout = None
            self._static_rows = None
            self._static_lay_json = None
            self._static_lay_bytes = None
            self._layout = None
            self._prepared_bridge = None
        self._options = {
            "static_sizes": self._static,
            "contraction": numerics.fp_contract,
            "exact_division": numerics.exact_division,
        }
        self.artifact = SimpleNamespace(entry=None, repeatable=True)
        self._entries = {}
        self._entries_order = deque()
        self._resolved = {}
        self._resolved_order = deque()
        self._resolved_snap = {}
        self._dynamic_layouts = {}
        self._dynamic_layouts_order = deque()
        self._dynamic_layouts_snap = {}
        self._prepared = None
        self._prepared_handles = bridge._PreparedHandleCache(
            self._device_index, MAX_BRIDGED_CACHE
        )
        self._lock = threading.RLock()
        self._launch_counter = validation.ShardedCounter()
        self._init_fast_bridged(contract.launch_check)

    def _fast_bridged_spec(self, packed, tensors, ptrs, span_bytes):
        effects = self._semantic.get("effects")
        if effects and (effects.get("rng") or effects.get("mutation")):
            return None
        align_key = _ptr_align_tuple(ptrs)
        narrow_key = _narrow_mask(span_bytes)
        if self._static_layout is not None:
            if not self._static_rows:
                return None
            prep_key = (align_key, narrow_key)
        else:
            geom_key = tuple(packed[i] for i in self._geom_slots)
            prep_key = (geom_key, align_key, narrow_key)
        cached = self._prepared_handles.get(prep_key)
        if cached is None:
            return None
        hid, rows = cached
        if not rows:
            return None
        return (
            int(hid),
            tuple(range(len(ptrs))),
            tuple(int(b) for b in span_bytes),
            True,
            None,
        )

    def _resolve_candidate_fast(
        self, device, resolved_layout, lay_json, packed, *, lay_bytes=None
    ):
        """Resolves a concrete qualified CubeK candidate for ``CUBEK_RULE`` launches.

        Static plans with a concrete opaque candidate name return it directly.
        Dynamic ``CUBEK_RULE`` launches query CubeK's own ``select_by_rule`` +
        ``try_prepare_problem`` via ``bridge._composed_reduce_select_cached``
        (bounded FIFO cap 256 with immutable snapshot reads) and verify
        ``cubek_qualification_reason`` so dynamic rule resolution can never
        execute an unqualified realization.
        """
        if self._candidate != CUBEK_RULE:
            return self._candidate, self._cand_bytes
        key = (
            device,
            tuple(resolved_layout["outer"]["dims"]),
            tuple(resolved_layout["outer"]["strides"]),
            tuple(resolved_layout["reduction"]["dims"]),
            tuple(resolved_layout["reduction"]["strides"]),
        )
        cached = self._resolved_snap.get(key)
        if cached is None:
            cname = bridge._composed_reduce_select_cached(
                device,
                self._sem_json,
                lay_json,
                packed,
                sem_bytes=self._sem_bytes,
                lay_bytes=lay_bytes,
            )
            qual_why = legality.cubek_qualification_reason(
                PhysicalCandidate(COMPOSED_REDUCE, candidate=cname),
                self._semantic,
                packed,
            )
            if qual_why is not None:
                raise bridge.BridgeError(
                    f"composed CubeK rule resolved unqualified candidate {cname!r}: {qual_why}"
                )
            cached = (cname, cname.encode(), True, None)
            with self._lock:
                existing = self._resolved.get(key)
                if existing is not None:
                    cached = existing
                else:
                    if len(self._resolved) >= MAX_BRIDGED_CACHE:
                        oldest = self._resolved_order.popleft()
                        self._resolved.pop(oldest, None)
                    self._resolved[key] = cached
                    self._resolved_order.append(key)
                    self._resolved_snap = dict(self._resolved)
        cname, cand_bytes, _entry_ok, _qual_why = cached
        return cname, cand_bytes

    def _resolve_candidate(self, scalars, tensors, resolved_layout):
        device = next(
            (t.get_device() for t in tensors if hasattr(t, "is_cuda") and t.is_cuda),
            None,
        )
        if device is None:
            raise bridge.BridgeError(
                "composed reduce requires at least one CUDA tensor"
            )
        packed = self.contract.slots(scalars)
        lay_json = json.dumps(resolved_layout, sort_keys=True, separators=(",", ":"))
        return self._resolve_candidate_fast(device, resolved_layout, lay_json, packed)

    def _check_validated(self, packed, tensors, ptrs):
        """Enforces effects parity (even if descriptor metadata is mutated) on
        top of ``self.contract._validate_bridge``."""
        effects = self._semantic.get("effects")
        if effects and (effects.get("rng") or effects.get("mutation")):
            raise LaunchContractError(
                "effects", "composed_reduce_launch refuses rng or mutation effects"
            )

    def _launch_validated(
        self, packed, tensors, ptrs, span_bytes, *, record_stream=None
    ):
        align_key = _ptr_align_tuple(ptrs)
        narrow_key = _narrow_mask(span_bytes)
        if self._static_layout is not None:
            rows = self._static_rows
            if rows:
                prep_key = (align_key, narrow_key)
                cached = self._prepared_handles.get(prep_key)
                if cached is not None:
                    hid, _ = cached
                    if bridge._launch_prepared_raw(
                        self._device_index,
                        hid,
                        tensors,
                        ptrs,
                        span_bytes,
                        packed_scalars=packed,
                        record_stream=record_stream,
                    ):
                        return rows
                    self._prepared_handles.invalidate(prep_key, hid)
                if self._candidate != CUBEK_RULE:
                    cand_bytes = self._cand_bytes
                else:
                    _, cand_bytes = self._resolve_candidate_fast(
                        self._device_index,
                        self._static_layout,
                        self._static_lay_json,
                        packed,
                        lay_bytes=self._static_lay_bytes,
                    )
                hid = bridge._prepare_composed_reduce_raw(
                    self._device_index,
                    self._sem_bytes,
                    self._static_lay_bytes,
                    cand_bytes,
                    ptrs,
                    span_bytes,
                    packed,
                    **self._options,
                )
                hid, _ = self._prepared_handles.put_if_absent(prep_key, hid, rows)
                if not bridge._launch_prepared_raw(
                    self._device_index,
                    hid,
                    tensors,
                    ptrs,
                    span_bytes,
                    packed_scalars=packed,
                    record_stream=record_stream,
                ):
                    self._prepared_handles.invalidate(prep_key, hid)
                    raise bridge.BridgeError(
                        "prepared composed handle evicted immediately before launch"
                    )
            return rows

        geom_key = tuple(packed[i] for i in self._geom_slots)
        prep_key = (geom_key, align_key, narrow_key)
        cached_prep = self._prepared_handles.get(prep_key)
        if cached_prep is not None:
            hid, rows = cached_prep
            if bridge._launch_prepared_raw(
                self._device_index,
                hid,
                tensors,
                ptrs,
                span_bytes,
                packed_scalars=packed,
                record_stream=record_stream,
            ):
                return rows
            self._prepared_handles.invalidate(prep_key, hid)

        cached = self._dynamic_layouts_snap.get(geom_key)
        if cached is not None:
            lay_bytes, rows, cand_bytes = cached
        else:
            rows = evaluate(self._outer, packed)
            if not rows:
                return 0
            resolved_layout, reason = legality.composed_operand(
                self._semantic, self._raw_layouts, packed
            )
            if reason is not None:
                raise LaunchContractError("layout", reason)
            domain_err = validation.validate_composed_domain(
                self._semantic, resolved_layout, packed
            )
            if domain_err is not None:
                raise LaunchContractError("layout", domain_err)
            lay_json = json.dumps(
                resolved_layout, sort_keys=True, separators=(",", ":")
            )
            lay_bytes = lay_json.encode()
            _, cand_bytes = self._resolve_candidate_fast(
                self._device_index,
                resolved_layout,
                lay_json,
                packed,
                lay_bytes=lay_bytes,
            )
            cached = (lay_bytes, rows, cand_bytes)
            with self._lock:
                existing = self._dynamic_layouts.get(geom_key)
                if existing is not None:
                    lay_bytes, rows, cand_bytes = existing
                else:
                    if len(self._dynamic_layouts) >= MAX_BRIDGED_CACHE:
                        oldest = self._dynamic_layouts_order.popleft()
                        self._dynamic_layouts.pop(oldest, None)
                    self._dynamic_layouts[geom_key] = cached
                    self._dynamic_layouts_order.append(geom_key)
                    self._dynamic_layouts_snap = dict(self._dynamic_layouts)
        hid = bridge._prepare_composed_reduce_raw(
            self._device_index,
            self._sem_bytes,
            lay_bytes,
            cand_bytes,
            ptrs,
            span_bytes,
            packed,
            **self._options,
        )
        hid, _ = self._prepared_handles.put_if_absent(prep_key, hid, rows)
        if not bridge._launch_prepared_raw(
            self._device_index,
            hid,
            tensors,
            ptrs,
            span_bytes,
            packed_scalars=packed,
            record_stream=record_stream,
        ):
            self._prepared_handles.invalidate(prep_key, hid)
            raise bridge.BridgeError(
                "prepared composed handle evicted immediately before launch"
            )
        return rows


class ComposedCompiled(BridgedCompiled):
    """A composed plan in ``CompiledKernel``'s place."""

    def __init__(self, semantic, plan, layouts, contract, *, numerics):
        self.plan = plan
        self.semantic = semantic
        self.directory = None
        self.cache_hit = True
        self.kernel = ComposedKernel(semantic, plan, layouts, contract, numerics)
        self.entrypoint = None
        self.load_compile_ms = 0.0


class BridgedScanKernel(fast_dispatch.FastDispatchBase):
    """Zero-tuning deterministic CubeK scan kernel (``SingleCube``, ``SplitScan``, ``MultiPass``).

    Validates runtime scalars, tensor devices/dtypes/layouts/spans, and output
    aliasing via ``runtime.validation`` before launching through the prepared
    CubeK scan bridge handle. Refuses cold handle preparation inside CUDA graph
    capture while allowing warm prepared replays (recording workspace zero-fill
    and kernel nodes cleanly on the capture stream).
    """

    def __init__(self, semantic, device, *, numerics=None):
        self.semantic = copy.deepcopy(semantic)
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        self._device_index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        self.numerics = numerics
        self._sem_bytes = json.dumps(self.semantic, sort_keys=True).encode()
        self._buffers = tuple(self.semantic["buffers"])
        self._num_buffers = len(self._buffers)
        self._dtypes = tuple(
            dtypes.BY_NAME[b["dtype"]].torch_dtype for b in self._buffers
        )
        self._elem_sizes = tuple(dt.itemsize for dt in self._dtypes)
        self._accesses = tuple(b["access"] for b in self._buffers)
        self._partial_writes = tuple(
            bool(b.get("partial_write", False)) for b in self._buffers
        )
        self._write_by_buf = validation.collect_write_indices(
            self.semantic.get("ops") or (), default_scope="reduction"
        )
        self._outputs = tuple(
            i
            for i, b in enumerate(self._buffers)
            if b["access"] in ("write", "read_write")
        )
        self._outputs_set = frozenset(self._outputs)
        self._scalars = tuple(self.semantic.get("scalars") or ())
        self._is_float = tuple(s["dtype"] == "float64" for s in self._scalars)
        self._is_positive = tuple(bool(s.get("positive", False)) for s in self._scalars)
        self._num_scalars = len(self._scalars)
        self._outer_rule = self.semantic["outer"]
        self._extent_rule = self.semantic["reduction_extent"]
        self._static_shape = (
            self._outer_rule.get("op") == "constant"
            and self._extent_rule.get("op") == "constant"
        )
        self._prepared_handles = bridge._PreparedHandleCache(self._device_index)
        self._launch_counter = validation.ShardedCounter()
        self._target_dev = torch.device("cuda", self._device_index)
        self._fast_version = 0
        self._fast_key_slots = validation.geometry_scalar_slots(self.semantic)
        self._fast_enabled = bool(
            self._fast_init(
                self._device_index,
                self._num_buffers,
                self._num_scalars,
                self._fast_key_slots,
                self._is_float,
                self._is_positive,
                self._fast_key_slots,
            )
        )
        self._static_meta = None
        if self._num_scalars == 0:
            outer0 = int(rules.evaluate(self._outer_rule, ()))
            extent0 = int(rules.evaluate(self._extent_rule, ()))
            buf_meta = []
            for i, (buf, dt, es, access, partial_w) in enumerate(
                zip(
                    self._buffers,
                    self._dtypes,
                    self._elem_sizes,
                    self._accesses,
                    self._partial_writes,
                    strict=True,
                )
            ):
                sz = tuple(int(rules.evaluate(r, ())) for r in buf["size"])
                st = tuple(int(rules.evaluate(r, ())) for r in buf["stride"])
                off = int(rules.evaluate(buf["offset"], ())) if "offset" in buf else 0
                layout_err = None
                if off < 0 or any(s < 0 for s in sz) or any(s < 0 for s in st):
                    layout_err = "scan layout has negative offset, size, or stride"
                elif access in (
                    "write",
                    "read_write",
                ) and not validation.layout_is_injective(sz, st):
                    layout_err = "scan writable layout is non-injective (broadcast or overlapping)"
                elif (
                    access == "read_write" or partial_w
                ) and not validation.write_indices_injective_and_confined(
                    self._write_by_buf.get(i, ()), sz, st, off, (), outer0, extent0
                ):
                    layout_err = (
                        "scan read_write or partial_write store indices are not "
                        "provably injective and confined"
                    )
                s_bytes = (
                    0
                    if layout_err is not None
                    else validation.span_elems(sz, st, off) * es
                )
                view = (
                    (sz, st, es, off)
                    if (
                        layout_err is None
                        and access in ("write", "read_write")
                        and validation.store_indices_confined_to_view(
                            self._write_by_buf.get(i, ()),
                            sz,
                            st,
                            off,
                            (),
                            outer0,
                            extent0,
                        )
                    )
                    else None
                )
                buf_meta.append((dt, es, sz, st, s_bytes, view, layout_err))
            self._static_meta = (outer0, extent0, tuple(buf_meta))

    @property
    def launch_count(self):
        return self._launch_counter.value + self._fast_launch_count()

    def _try_register_scan_fast(
        self, fast_version, packed, ptrs, outer, extent, hid, ws_words, buf_specs
    ):
        if (
            ws_words != 0
            or not self._fast_enabled
            or outer <= 0
            or extent <= 0
            or bridge._launch_prepared_scan_validated is not _ORIG_LAUNCH_PREPARED_SCAN
            or trace.enabled()
            or _capturing(self.device)
        ):
            return
        specs = []
        for idx, (dt, es, sz, st, s_bytes, view) in enumerate(buf_specs):
            if len(sz) > 8:
                return
            st_code = fast_dispatch.scalar_type_code(dt)
            if st_code is None:
                return
            specs.append(
                (
                    st_code,
                    int(es),
                    1,
                    1 if idx in self._outputs_set else 0,
                    1 if view is not None else 0,
                    tuple(int(s) for s in sz),
                    tuple(int(s) for s in st),
                    int(s_bytes),
                    -1,
                    -1,
                )
            )
        _red_ptr, scan_ptr, _sort_ptr, err_ptr = _bridge_launch_ptrs()
        key_vals = tuple(packed[i] for i in self._fast_key_slots)
        align_key = tuple(ALIGN_CLASS[p & 15] for p in ptrs)
        self._fast_register_scan(
            fast_version,
            int(outer * extent),
            key_vals,
            align_key,
            tuple(specs),
            int(hid),
            scan_ptr,
            err_ptr,
            bridge.BridgeError,
            int(outer),
            int(extent),
            1 if bridge.RECORD_STREAM else 0,
        )

    def _call_slow(self, scalars, *tensors, record_stream=None):
        fast_version = self._fast_version
        if len(tensors) != self._num_buffers:
            raise ValueError(
                f"scan runtime buffer count {len(tensors)} != declared {self._num_buffers}"
            )
        if len(scalars) != self._num_scalars:
            raise ValueError(
                f"scan runtime scalar count {len(scalars)} != declared {self._num_scalars}"
            )
        target_dev = self._target_dev
        ptrs = []
        avail_bytes = []
        storage_ptrs = []
        span_bytes = []
        views = []
        buf_specs = []
        if self._static_meta is not None:
            packed = ()
            outer, extent, buf_meta = self._static_meta
            if outer < 0 or extent < 0:
                raise ValueError(f"negative scan extent ({outer}, {extent})")
            for idx, (
                tensor,
                (
                    expected_dt,
                    elem_size,
                    exp_size,
                    exp_stride,
                    s_bytes,
                    view,
                    layout_err,
                ),
            ) in enumerate(zip(tensors, buf_meta, strict=True)):
                if layout_err is not None:
                    raise ValueError(f"scan tensor {idx}: {layout_err}")
                if tensor.device != target_dev:
                    raise ValueError(
                        f"scan tensor {idx} on {tensor.device}, expected {target_dev}"
                    )
                if tensor.is_neg() or tensor.is_conj():
                    raise ValueError(
                        f"scan tensor {idx} cannot be a lazy neg or conj view"
                    )
                if tensor.dtype != expected_dt:
                    raise ValueError(
                        f"scan tensor {idx} dtype {tensor.dtype}, expected {expected_dt}"
                    )
                if tensor.shape != exp_size or (
                    tensor.stride() != exp_stride
                    and not validation.layout_matches(
                        tensor.shape, tensor.stride(), exp_size, exp_stride
                    )
                ):
                    raise ValueError(
                        f"scan tensor {idx} layout {tuple(tensor.shape)}/{tuple(tensor.stride())} "
                        f"!= expected {exp_size}/{exp_stride}"
                    )
                storage = tensor.untyped_storage()
                avail = storage.nbytes() - tensor.storage_offset() * elem_size
                if s_bytes > avail:
                    raise ValueError(f"scan tensor {idx} layout exceeds storage")
                ptrs.append(tensor.data_ptr())
                avail_bytes.append(max(0, avail))
                storage_ptrs.append(storage.data_ptr())
                span_bytes.append(s_bytes)
                views.append(view)
                buf_specs.append(
                    (expected_dt, elem_size, exp_size, exp_stride, s_bytes, view)
                )
        else:
            packed = validation.pack_scalars(
                scalars, self._is_float, self._is_positive, check_domain=True
            )
            outer = int(rules.evaluate(self._outer_rule, packed))
            extent = int(rules.evaluate(self._extent_rule, packed))
            if outer < 0 or extent < 0:
                raise ValueError(f"negative scan extent ({outer}, {extent})")
            for idx, (
                tensor,
                buf,
                expected_dt,
                elem_size,
                access,
                partial_w,
            ) in enumerate(
                zip(
                    tensors,
                    self._buffers,
                    self._dtypes,
                    self._elem_sizes,
                    self._accesses,
                    self._partial_writes,
                    strict=True,
                )
            ):
                if tensor.device != target_dev:
                    raise ValueError(
                        f"scan tensor {idx} on {tensor.device}, expected {target_dev}"
                    )
                if tensor.is_neg() or tensor.is_conj():
                    raise ValueError(
                        f"scan tensor {idx} cannot be a lazy neg or conj view"
                    )
                if tensor.dtype != expected_dt:
                    raise ValueError(
                        f"scan tensor {idx} dtype {tensor.dtype}, expected {expected_dt}"
                    )
                exp_size = tuple(int(rules.evaluate(r, packed)) for r in buf["size"])
                exp_stride = tuple(
                    int(rules.evaluate(r, packed)) for r in buf["stride"]
                )
                exp_offset = (
                    int(rules.evaluate(buf["offset"], packed)) if "offset" in buf else 0
                )
                if (
                    exp_offset < 0
                    or any(s < 0 for s in exp_size)
                    or any(s < 0 for s in exp_stride)
                ):
                    raise ValueError(
                        f"scan tensor {idx} layout has negative offset, size, or stride"
                    )
                if tensor.shape != exp_size or (
                    tensor.stride() != exp_stride
                    and not validation.layout_matches(
                        tensor.shape, tensor.stride(), exp_size, exp_stride
                    )
                ):
                    raise ValueError(
                        f"scan tensor {idx} layout {tuple(tensor.shape)}/{tuple(tensor.stride())} "
                        f"!= expected {exp_size}/{exp_stride}"
                    )
                if access in (
                    "write",
                    "read_write",
                ) and not validation.layout_is_injective(exp_size, exp_stride):
                    raise ValueError(
                        f"scan tensor {idx} writable layout is non-injective "
                        "(broadcast or overlapping)"
                    )
                if (
                    access == "read_write" or partial_w
                ) and not validation.write_indices_injective_and_confined(
                    self._write_by_buf.get(idx, ()),
                    exp_size,
                    exp_stride,
                    exp_offset,
                    packed,
                    outer,
                    extent,
                ):
                    raise ValueError(
                        f"scan tensor {idx} read_write or partial_write store indices "
                        "are not provably injective and confined"
                    )
                storage = tensor.untyped_storage()
                avail = storage.nbytes() - tensor.storage_offset() * elem_size
                s_elems = validation.span_elems(exp_size, exp_stride, exp_offset)
                s_bytes = s_elems * elem_size
                if s_bytes > avail:
                    raise ValueError(f"scan tensor {idx} layout exceeds storage")
                ptrs.append(tensor.data_ptr())
                avail_bytes.append(max(0, avail))
                storage_ptrs.append(storage.data_ptr())
                span_bytes.append(s_bytes)
                if access in (
                    "write",
                    "read_write",
                ) and validation.store_indices_confined_to_view(
                    self._write_by_buf.get(idx, ()),
                    exp_size,
                    exp_stride,
                    exp_offset,
                    packed,
                    outer,
                    extent,
                ):
                    v_item = (exp_size, exp_stride, elem_size, exp_offset)
                else:
                    v_item = None
                views.append(v_item)
                buf_specs.append(
                    (expected_dt, elem_size, exp_size, exp_stride, s_bytes, v_item)
                )

        if outer == 0 or extent == 0:
            return

        if (
            validation.check_output_aliasing(
                storage_ptrs,
                ptrs,
                span_bytes,
                self._outputs,
                self._outputs_set,
                views=tuple(views),
            )
            is not None
        ):
            raise ValueError(
                "scan output buffers must not alias inputs or other outputs"
            )

        prep_key = (outer, extent)
        entry = self._prepared_handles.get(prep_key)
        if entry is not None:
            hid, ws_words = entry
            code = bridge._launch_prepared_scan_validated(
                self._device_index,
                hid,
                tensors,
                ptrs,
                avail_bytes,
                packed,
                outer,
                extent,
                ws_words=ws_words,
                record_stream=record_stream,
            )
            if code == 0:
                self._launch_counter.inc()
                if record_stream is None:
                    self._try_register_scan_fast(
                        fast_version,
                        packed,
                        ptrs,
                        outer,
                        extent,
                        hid,
                        ws_words,
                        buf_specs,
                    )
                return
            self._prepared_handles.invalidate(prep_key, hid)

        if bridge.ffi._stream_is_capturing(bridge.ffi._stream(self._device_index)):
            raise RuntimeError(
                "prepare scan kernel before CUDA graph capture (cold shape inside capture)"
            )

        hid, ws_words = bridge.prepare_scan(
            self._device_index,
            self._sem_bytes,
            outer,
            extent,
            static_sizes=self._static_shape,
            numerics=self.numerics,
        )
        hid, ws_words = self._prepared_handles.put_if_absent(prep_key, hid, ws_words)
        code = bridge._launch_prepared_scan_validated(
            self._device_index,
            hid,
            tensors,
            ptrs,
            avail_bytes,
            packed,
            outer,
            extent,
            ws_words=ws_words,
            record_stream=record_stream,
        )
        if code != 0:
            self._prepared_handles.invalidate(prep_key, hid)
            raise bridge.BridgeError(
                "prepared scan handle evicted immediately before launch"
            )
        self._launch_counter.inc()
        if record_stream is None:
            self._try_register_scan_fast(
                fast_version, packed, ptrs, outer, extent, hid, ws_words, buf_specs
            )


class BridgedSortKernel(fast_dispatch.FastDispatchBase):
    """Zero-tuning launcher for `cubek-sort` persistent bitonic sort kernels.

    Validates runtime scalars, tensor devices/dtypes/layouts/spans, and output
    aliasing via ``runtime.validation`` before launching through the prepared
    CubeK sort bridge handle. Refuses cold handle preparation inside CUDA graph
    capture while allowing warm prepared replays cleanly on the capture stream.
    """

    def __init__(self, semantic, device, *, numerics=None):
        self.semantic = copy.deepcopy(semantic)
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        self._device_index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        self.numerics = numerics
        self._sem_bytes = json.dumps(self.semantic, sort_keys=True).encode()
        self._buffers = tuple(self.semantic["buffers"])
        self._num_buffers = len(self._buffers)
        self._dtypes = tuple(
            dtypes.BY_NAME[b["dtype"]].torch_dtype for b in self._buffers
        )
        self._elem_sizes = tuple(dt.itemsize for dt in self._dtypes)
        self._accesses = tuple(b["access"] for b in self._buffers)
        self._partial_writes = tuple(
            bool(b.get("partial_write", False)) for b in self._buffers
        )
        self._write_by_buf = validation.collect_write_indices(
            self.semantic.get("ops") or (), default_scope="reduction"
        )
        self._outputs = tuple(
            i
            for i, b in enumerate(self._buffers)
            if b["access"] in ("write", "read_write")
        )
        self._outputs_set = frozenset(self._outputs)
        self._scalars = tuple(self.semantic.get("scalars") or ())
        self._is_float = tuple(s["dtype"] == "float64" for s in self._scalars)
        self._is_positive = tuple(bool(s.get("positive", False)) for s in self._scalars)
        self._num_scalars = len(self._scalars)
        self._outer_rule = self.semantic["outer"]
        self._extent_rule = self.semantic["reduction_extent"]
        self._static_shape = (
            self._outer_rule.get("op") == "constant"
            and self._extent_rule.get("op") == "constant"
        )
        self._prepared_handles = bridge._PreparedHandleCache(self._device_index)
        self._launch_counter = validation.ShardedCounter()
        self._target_dev = torch.device("cuda", self._device_index)
        self._fast_version = 0
        self._fast_key_slots = validation.geometry_scalar_slots(self.semantic)
        self._fast_enabled = bool(
            self._fast_init(
                self._device_index,
                self._num_buffers,
                self._num_scalars,
                self._fast_key_slots,
                self._is_float,
                self._is_positive,
                self._fast_key_slots,
            )
        )
        self._static_meta = None
        if self._num_scalars == 0:
            outer0 = int(rules.evaluate(self._outer_rule, ()))
            extent0 = int(rules.evaluate(self._extent_rule, ()))
            buf_meta = []
            for i, (buf, dt, es, access, partial_w) in enumerate(
                zip(
                    self._buffers,
                    self._dtypes,
                    self._elem_sizes,
                    self._accesses,
                    self._partial_writes,
                    strict=True,
                )
            ):
                sz = tuple(int(rules.evaluate(r, ())) for r in buf["size"])
                st = tuple(int(rules.evaluate(r, ())) for r in buf["stride"])
                off = int(rules.evaluate(buf["offset"], ())) if "offset" in buf else 0
                layout_err = None
                if off < 0 or any(s < 0 for s in sz) or any(s < 0 for s in st):
                    layout_err = "sort layout has negative offset, size, or stride"
                elif access in (
                    "write",
                    "read_write",
                ) and not validation.layout_is_injective(sz, st):
                    layout_err = "sort writable layout is non-injective (broadcast or overlapping)"
                elif (
                    access == "read_write" or partial_w
                ) and not validation.write_indices_injective_and_confined(
                    self._write_by_buf.get(i, ()), sz, st, off, (), outer0, extent0
                ):
                    layout_err = (
                        "sort read_write or partial_write store indices are not "
                        "provably injective and confined"
                    )
                s_bytes = (
                    0
                    if layout_err is not None
                    else validation.span_elems(sz, st, off) * es
                )
                view = (
                    (sz, st, es, off)
                    if (
                        layout_err is None
                        and access in ("write", "read_write")
                        and validation.store_indices_confined_to_view(
                            self._write_by_buf.get(i, ()),
                            sz,
                            st,
                            off,
                            (),
                            outer0,
                            extent0,
                        )
                    )
                    else None
                )
                buf_meta.append((dt, es, sz, st, s_bytes, view, layout_err))
            self._static_meta = (outer0, extent0, tuple(buf_meta))

    @property
    def launch_count(self):
        return self._launch_counter.value + self._fast_launch_count()

    def _try_register_sort_fast(
        self, fast_version, packed, ptrs, outer, extent, hid, buf_specs
    ):
        if (
            not self._fast_enabled
            or outer <= 0
            or extent <= 0
            or bridge._launch_prepared_sort_validated is not _ORIG_LAUNCH_PREPARED_SORT
            or trace.enabled()
            or _capturing(self.device)
        ):
            return
        specs = []
        for idx, (dt, es, sz, st, s_bytes, view) in enumerate(buf_specs):
            if len(sz) > 8:
                return
            st_code = fast_dispatch.scalar_type_code(dt)
            if st_code is None:
                return
            specs.append(
                (
                    st_code,
                    int(es),
                    1,
                    1 if idx in self._outputs_set else 0,
                    1 if view is not None else 0,
                    tuple(int(s) for s in sz),
                    tuple(int(s) for s in st),
                    int(s_bytes),
                    -1,
                    -1,
                )
            )
        _red_ptr, _scan_ptr, sort_ptr, err_ptr = _bridge_launch_ptrs()
        key_vals = tuple(packed[i] for i in self._fast_key_slots)
        align_key = tuple(ALIGN_CLASS[p & 15] for p in ptrs)
        self._fast_register_sort(
            fast_version,
            int(outer * extent),
            key_vals,
            align_key,
            tuple(specs),
            int(hid),
            sort_ptr,
            err_ptr,
            bridge.BridgeError,
            int(outer),
            int(extent),
            1 if bridge.RECORD_STREAM else 0,
        )

    def _call_slow(self, scalars, *tensors, record_stream=None):
        fast_version = self._fast_version
        if len(tensors) != self._num_buffers:
            raise ValueError(
                f"sort runtime buffer count {len(tensors)} != declared {self._num_buffers}"
            )
        if len(scalars) != self._num_scalars:
            raise ValueError(
                f"sort runtime scalar count {len(scalars)} != declared {self._num_scalars}"
            )
        target_dev = self._target_dev
        ptrs = []
        avail_bytes = []
        storage_ptrs = []
        span_bytes = []
        views = []
        buf_specs = []
        if self._static_meta is not None:
            packed = ()
            outer, extent, buf_meta = self._static_meta
            if outer < 0 or extent < 0:
                raise ValueError(f"negative sort extent ({outer}, {extent})")
            for idx, (
                tensor,
                (
                    expected_dt,
                    elem_size,
                    exp_size,
                    exp_stride,
                    s_bytes,
                    view,
                    layout_err,
                ),
            ) in enumerate(zip(tensors, buf_meta, strict=True)):
                if layout_err is not None:
                    raise ValueError(f"sort tensor {idx}: {layout_err}")
                if tensor.device != target_dev:
                    raise ValueError(
                        f"sort tensor {idx} on {tensor.device}, expected {target_dev}"
                    )
                if tensor.is_neg() or tensor.is_conj():
                    raise ValueError(
                        f"sort tensor {idx} cannot be a lazy neg or conj view"
                    )
                if tensor.dtype != expected_dt:
                    raise ValueError(
                        f"sort tensor {idx} dtype {tensor.dtype}, expected {expected_dt}"
                    )
                if tensor.shape != exp_size or (
                    tensor.stride() != exp_stride
                    and not validation.layout_matches(
                        tensor.shape, tensor.stride(), exp_size, exp_stride
                    )
                ):
                    raise ValueError(
                        f"sort tensor {idx} layout {tuple(tensor.shape)}/{tuple(tensor.stride())} "
                        f"!= expected {exp_size}/{exp_stride}"
                    )
                storage = tensor.untyped_storage()
                avail = storage.nbytes() - tensor.storage_offset() * elem_size
                if s_bytes > avail:
                    raise ValueError(f"sort tensor {idx} layout exceeds storage")
                ptrs.append(tensor.data_ptr())
                avail_bytes.append(max(0, avail))
                storage_ptrs.append(storage.data_ptr())
                span_bytes.append(s_bytes)
                views.append(view)
                buf_specs.append(
                    (expected_dt, elem_size, exp_size, exp_stride, s_bytes, view)
                )
        else:
            packed = validation.pack_scalars(
                scalars, self._is_float, self._is_positive, check_domain=True
            )
            outer = int(rules.evaluate(self._outer_rule, packed))
            extent = int(rules.evaluate(self._extent_rule, packed))
            if outer < 0 or extent < 0:
                raise ValueError(f"negative sort extent ({outer}, {extent})")
            for idx, (
                tensor,
                buf,
                expected_dt,
                elem_size,
                access,
                partial_w,
            ) in enumerate(
                zip(
                    tensors,
                    self._buffers,
                    self._dtypes,
                    self._elem_sizes,
                    self._accesses,
                    self._partial_writes,
                    strict=True,
                )
            ):
                if tensor.device != target_dev:
                    raise ValueError(
                        f"sort tensor {idx} on {tensor.device}, expected {target_dev}"
                    )
                if tensor.is_neg() or tensor.is_conj():
                    raise ValueError(
                        f"sort tensor {idx} cannot be a lazy neg or conj view"
                    )
                if tensor.dtype != expected_dt:
                    raise ValueError(
                        f"sort tensor {idx} dtype {tensor.dtype}, expected {expected_dt}"
                    )
                exp_size = tuple(int(rules.evaluate(r, packed)) for r in buf["size"])
                exp_stride = tuple(
                    int(rules.evaluate(r, packed)) for r in buf["stride"]
                )
                exp_offset = (
                    int(rules.evaluate(buf["offset"], packed)) if "offset" in buf else 0
                )
                if (
                    exp_offset < 0
                    or any(s < 0 for s in exp_size)
                    or any(s < 0 for s in exp_stride)
                ):
                    raise ValueError(
                        f"sort tensor {idx} layout has negative offset, size, or stride"
                    )
                if tensor.shape != exp_size or (
                    tensor.stride() != exp_stride
                    and not validation.layout_matches(
                        tensor.shape, tensor.stride(), exp_size, exp_stride
                    )
                ):
                    raise ValueError(
                        f"sort tensor {idx} layout {tuple(tensor.shape)}/{tuple(tensor.stride())} "
                        f"!= expected {exp_size}/{exp_stride}"
                    )
                if access in (
                    "write",
                    "read_write",
                ) and not validation.layout_is_injective(exp_size, exp_stride):
                    raise ValueError(
                        f"sort tensor {idx} writable layout is non-injective "
                        "(broadcast or overlapping)"
                    )
                if (
                    access == "read_write" or partial_w
                ) and not validation.write_indices_injective_and_confined(
                    self._write_by_buf.get(idx, ()),
                    exp_size,
                    exp_stride,
                    exp_offset,
                    packed,
                    outer,
                    extent,
                ):
                    raise ValueError(
                        f"sort tensor {idx} read_write or partial_write store indices "
                        "are not provably injective and confined"
                    )
                storage = tensor.untyped_storage()
                avail = storage.nbytes() - tensor.storage_offset() * elem_size
                s_elems = validation.span_elems(exp_size, exp_stride, exp_offset)
                s_bytes = s_elems * elem_size
                if s_bytes > avail:
                    raise ValueError(f"sort tensor {idx} layout exceeds storage")
                ptrs.append(tensor.data_ptr())
                avail_bytes.append(max(0, avail))
                storage_ptrs.append(storage.data_ptr())
                span_bytes.append(s_bytes)
                if access in (
                    "write",
                    "read_write",
                ) and validation.store_indices_confined_to_view(
                    self._write_by_buf.get(idx, ()),
                    exp_size,
                    exp_stride,
                    exp_offset,
                    packed,
                    outer,
                    extent,
                ):
                    v_item = (exp_size, exp_stride, elem_size, exp_offset)
                else:
                    v_item = None
                views.append(v_item)
                buf_specs.append(
                    (expected_dt, elem_size, exp_size, exp_stride, s_bytes, v_item)
                )

        if outer == 0 or extent == 0:
            return

        if (
            validation.check_output_aliasing(
                storage_ptrs,
                ptrs,
                span_bytes,
                self._outputs,
                self._outputs_set,
                views=tuple(views),
            )
            is not None
        ):
            raise ValueError(
                "sort output buffers must not alias inputs or other outputs"
            )

        if self._static_meta is not None:
            prep_key = (outer, extent)
        else:
            prep_key = 1 if extent <= 1 else (1 << (extent - 1).bit_length())
        entry = self._prepared_handles.get(prep_key)
        if entry is not None:
            hid, _ = entry
            code = bridge._launch_prepared_sort_validated(
                self._device_index,
                hid,
                tensors,
                ptrs,
                avail_bytes,
                packed,
                outer,
                extent,
                record_stream=record_stream,
            )
            if code == 0:
                self._launch_counter.inc()
                if record_stream is None:
                    self._try_register_sort_fast(
                        fast_version, packed, ptrs, outer, extent, hid, buf_specs
                    )
                return
            self._prepared_handles.invalidate(prep_key, hid)

        if bridge.ffi._stream_is_capturing(bridge.ffi._stream(self._device_index)):
            raise RuntimeError(
                "prepare sort kernel before CUDA graph capture (cold shape inside capture)"
            )

        hid = bridge.prepare_sort(
            self._device_index,
            self._sem_bytes,
            outer,
            extent,
            static_sizes=self._static_shape,
            numerics=self.numerics,
        )
        hid, _ = self._prepared_handles.put_if_absent(prep_key, hid, 0)
        code = bridge._launch_prepared_sort_validated(
            self._device_index,
            hid,
            tensors,
            ptrs,
            avail_bytes,
            packed,
            outer,
            extent,
            record_stream=record_stream,
        )
        if code != 0:
            self._prepared_handles.invalidate(prep_key, hid)
            raise bridge.BridgeError(
                "prepared sort handle evicted immediately before launch"
            )
        self._launch_counter.inc()
        if record_stream is None:
            self._try_register_sort_fast(
                fast_version, packed, ptrs, outer, extent, hid, buf_specs
            )
