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

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.inductor.legality import bridged_rows
from cubecl_torch.runtime import bridge
from cubecl_torch.runtime.launch import LaunchContractError


class BridgedKernel:
    """``LoadedKernel``'s interface over ``bridge.sum_rows_unchecked``.

    ``contract`` is the frozen plan's ``LoadedKernel`` for the same descriptor:
    each launch is validated by it, and its resources describe the device.
    ``artifact.entry`` names the CUDA kernel CubeK launches for the shape last
    prepared, for the benchmarker's CUPTI events.
    """

    def __init__(self, semantic, plan, contract, numerics):
        self.contract = contract
        self.device = contract.device
        self.resources = contract.resources
        self.attributes = {}
        self.launch_check = contract.launch_check
        ops = semantic["ops"]
        self._input = next(op["buffer"] for op in ops if op["op"] == "load")
        self._output = next(op["buffer"] for op in ops if op["op"] == "store")
        self._semantic = semantic
        self._rows = {}
        self._outer = semantic["outer"]
        self._extent = semantic["reduction_extent"]
        self._options = {
            # Inductor writes static sizes as literals: so does CubeCL, given
            # the layout.
            "static_sizes": all(
                semantic[k]["op"] == "constant" for k in ("outer", "reduction_extent")
            ),
            "contraction": numerics.fp_contract,
            "exact_division": numerics.exact_division,
        }
        self._candidate = plan.candidate
        self.artifact = SimpleNamespace(entry=None, repeatable=True)
        self._entries = {}
        self._prepared = None
        self._lock = threading.RLock()
        self._launch_count = 0

    @property
    def launch_count(self):
        with self._lock:
            return self._launch_count

    def geometry(self, scalars):
        return self.contract.geometry(scalars)

    def _launch(self, scalars, tensors):
        rows = evaluate(self._outer, scalars)
        if rows:
            cols = evaluate(self._extent, scalars)
            bridge.sum_rows_unchecked(
                tensors[self._input],
                tensors[self._output],
                rows,
                cols,
                self._candidate,
                **self._options,
            )
        return rows

    def _check(self, scalars, tensors):
        """The runtime facts legality proved for the tuner's class."""
        if any(
            tensors[i].data_ptr() % bridge.ALIGNMENT
            for i in (self._input, self._output)
        ):
            raise LaunchContractError(
                "layout", "bridged rows and output must be 16-byte aligned"
            )
        key = tuple(scalars)
        if key not in self._rows:
            if len(self._rows) >= 64:
                self._rows.clear()
            self._rows[key] = bridged_rows(self._semantic, scalars)
        if not self._rows[key]:
            raise LaunchContractError(
                "layout", "bridged rows must be contiguous and non-empty"
            )

    def __call__(self, scalars, *tensors):
        with self._lock:
            self.contract._validate(scalars, tensors)
            self._check(scalars, tensors)
            if self.launch_check is not None:
                self.launch_check(scalars, tensors)
            if self._launch(scalars, tensors):
                self._launch_count += 1
            return tensors[-1]

    def _entry(self, scalars, tensors):
        """The CUDA kernel CubeK launches for this shape, from one profiled
        launch (filtering to entries observed compiling by CubeCL so workspace
        arrival-counter memsets are excluded)."""
        key = tuple(scalars)
        if key not in self._entries:
            dev = torch.device(self.device)
            device_index = (
                torch.cuda.current_device() if dev.index is None else dev.index
            )
            torch.cuda.synchronize(self.device)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as profiler:
                self(scalars, *tensors)
                torch.cuda.synchronize(self.device)
            cuda_events = {
                e.name()
                for e in profiler.profiler.kineto_results.events()
                if e.device_type() == torch.autograd.DeviceType.CUDA
                and e.activity_type() != "gpu_user_annotation"
            }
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
            self._entries[key] = names.pop()
        return self._entries[key]

    @contextmanager
    def prepared(self, scalars, *tensors):
        """Offline timing scope; ordinary launches retain no user tensor refs."""
        with self._lock, torch.cuda.device(self.device):
            if self._prepared is not None:
                raise ValueError("nested prepared timing scope")
            self(scalars, *tensors)
            self.artifact.entry = self._entry(scalars, tensors)
            self._prepared = (scalars, tensors)
            try:
                yield self
            finally:
                self._prepared = None

    def observed(self):
        """The CUDA source and PTX of each kernel this kernel's prepared shapes
        launched, as NVRTC took and returned them (``bridge.compiled_kernel``),
        in entry order: the files a compiled plan's directory would hold."""
        dev = torch.device(self.device)
        device = torch.cuda.current_device() if dev.index is None else dev.index
        kernels = []
        for entry in sorted(set(self._entries.values())):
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
        scalars, tensors = self._prepared
        for _ in range(repeat):
            self._launch(scalars, tensors)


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

    def __call__(self, scalars, *tensors):
        return self.kernel(scalars, *tensors)


class FusedKernel(BridgedKernel):
    """``LoadedKernel``'s interface over ``bridge.fused_reduce``: the kernel's
    recorded body inside CubeK's reduce via ``TileOperand`` +
    ``DestinationLaunch``, launched by opaque ``plan.candidate`` name over the
    operand layout legality agreed."""

    def __init__(self, semantic, plan, layouts, contract, numerics):
        from cubecl_torch.inductor.legality import fused_operand

        self.contract = contract
        self.device = contract.device
        self.resources = contract.resources
        self.attributes = {}
        self.launch_check = contract.launch_check
        self._semantic = semantic
        self._outer = semantic["outer"]
        self._layout, reason = fused_operand(semantic, layouts)
        if reason is not None:
            raise ValueError(reason)
        self._candidate = plan.candidate
        self._numerics = {
            "contraction": numerics.fp_contract,
            "exact_division": numerics.exact_division,
        }
        self.artifact = SimpleNamespace(entry=None, repeatable=True)
        self._entries = {}
        self._prepared = None
        self._lock = threading.RLock()
        self._launch_count = 0

    def _launch(self, scalars, tensors):
        rows = evaluate(self._outer, scalars)
        if rows:
            bridge.fused_reduce(
                self._semantic,
                self._layout,
                tensors,
                self._candidate,
                **self._numerics,
            )
        return rows

    def _check(self, scalars, tensors):
        """The replay reads every buffer through its recorded indices: the
        contract's validation is the whole launch fact."""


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
