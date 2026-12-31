"""CubeCL matmul templates, fused-epilogue recording, and deferred realization selection."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
from typing import Any

import sympy
import torch
from torch._inductor import config, ir
from torch._inductor.codegen.simd import SIMDKernelFeatures
from torch._inductor.dependencies import MemoryDep
from torch._inductor.scheduler import (
    BaseSchedulerNode,
    FusionResult,
    SchedulerNode,
)
from torch._inductor.select_algorithm import ExternKernelCaller
from torch._inductor.virtualized import V
from torch._prims_common import get_computation_dtype
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.value_ranges import ValueRanges

from cubecl_torch.compiler.descriptor import MAX_BUFFERS
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.compiler.nvrtc import Numerics
from cubecl_torch.inductor import admission
from cubecl_torch.inductor.codegen import CubeCLKernel
from cubecl_torch.inductor.diagnostics import TraceLog
from cubecl_torch.inductor.matmul_runtime import (
    autotune_matmul_candidates,
    compile_matmul_template,
)
from cubecl_torch.inductor.ops_codegen import DTYPES, CubeCLOps, CubeCLValue
from cubecl_torch.runtime.bridge.matmul import DEFAULT_MATMUL_SHORTLIST_BUDGET

TRACE = TraceLog()

_MATMUL_OPS = frozenset({"mm", "addmm", "bmm", "baddbmm"})
_SUPPORTED_MATMUL_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})

# Test-only override to force CubeCL matmul templates in default mode without
# modifying production default-mode cost gating.
_FORCE_CUBECL_MATMUL_TEMPLATE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cubecl_force_matmul_template", default=False
)


@contextlib.contextmanager
def force_cubecl_matmul_template(enabled: bool = True):
    """Context manager forcing CubeCL matmul template realization (for tests)."""
    token = _FORCE_CUBECL_MATMUL_TEMPLATE.set(bool(enabled))
    try:
        yield
    finally:
        _FORCE_CUBECL_MATMUL_TEMPLATE.reset(token)


def is_cubecl_template_caller(choice: Any) -> bool:
    return bool(getattr(choice, "is_cubecl_template", False))


def is_cubecl_template_buffer(buf: Any) -> bool:
    if isinstance(buf, CubeCLTemplateBuffer):
        return True
    if isinstance(buf, ir.MultiTemplateBuffer):
        return any(is_cubecl_template_caller(c) for c in buf.choices)
    return False


def is_cubecl_template_node(node: Any) -> bool:
    if not isinstance(node, BaseSchedulerNode) or not node.is_template():
        return False
    tb = node.get_template_node()
    return is_cubecl_template_buffer(tb)


def _allow_tf32_for_matmul() -> bool:
    """Match PyTorch's active FP32 matmul TF32 policy."""
    return bool(torch.backends.cuda.matmul.allow_tf32)


def _int_hint(expr: Any, default: int = 1) -> int:
    if isinstance(expr, (int, sympy.Integer)):
        return int(expr)
    sym = sympy.sympify(expr)
    if sym.is_Integer:
        return int(sym)
    try:
        return int(V.graph.sizevars.optimization_hint(sym))
    except Exception:  # noqa: BLE001 - unbacked symbol
        try:
            return int(V.graph.sizevars.size_hint(sym, fallback=default))
        except Exception:  # noqa: BLE001
            return default


def _shape_hints(sizes: Any) -> tuple[int, ...]:
    return tuple(max(0, _int_hint(s, 1)) for s in sizes)


def _stride_hints(strides: Any) -> tuple[int, ...]:
    return tuple(max(0, _int_hint(s, 1)) for s in strides)


def _elem_bytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _is_legal_cubecl_matmul(
    op_name: str,
    kernel_inputs: Any,
    layout: ir.Layout,
) -> tuple[bool, dict[str, Any] | None]:
    """Check whether a matmul lowering is legally representable by CubeCL templates."""
    if op_name not in _MATMUL_OPS:
        return False, None
    device = layout.device
    if device is None or device.type != "cuda":
        return False, None

    nodes = list(kernel_inputs.nodes())
    scalars = dict(getattr(kernel_inputs, "_scalars", {}) or {})
    if op_name in ("mm", "bmm"):
        if len(nodes) != 2:
            return False, None
        inp_node = None
        lhs_node, rhs_node = nodes[0], nodes[1]
        alpha = 1.0
        beta = 0.0
    else:
        if len(nodes) != 3:
            return False, None
        inp_node, lhs_node, rhs_node = nodes[0], nodes[1], nodes[2]
        alpha = scalars.get("alpha", 1.0)
        beta = scalars.get("beta", 1.0)
        if not isinstance(alpha, (int, float)) or not isinstance(beta, (int, float)):
            return False, None
        # Degenerate alpha == 0 has no contraction; let extern handle it directly.
        if alpha == 0:
            return False, None

    lhs_dt = lhs_node.get_dtype()
    rhs_dt = rhs_node.get_dtype()
    out_dt = layout.dtype
    if lhs_dt != rhs_dt or lhs_dt not in _SUPPORTED_MATMUL_DTYPES:
        return False, None
    if out_dt != lhs_dt and not (
        lhs_dt in (torch.float16, torch.bfloat16) and out_dt == torch.float32
    ):
        return False, None
    if inp_node is not None and inp_node.get_dtype() not in _SUPPORTED_MATMUL_DTYPES:
        return False, None

    expected_rank = 3 if op_name in ("bmm", "baddbmm") else 2
    if (
        len(lhs_node.get_size()) != expected_rank
        or len(rhs_node.get_size()) != expected_rank
        or len(layout.size) != expected_rank
    ):
        return False, None

    # Reject negative strides cleanly.
    for node in (lhs_node, rhs_node):
        if any(sympy.sympify(s).is_negative is True for s in node.get_stride()):
            return False, None
    if any(sympy.sympify(s).is_negative is True for s in layout.stride):
        return False, None

    return True, {
        "op_name": op_name,
        "inp_node": inp_node,
        "lhs_node": lhs_node,
        "rhs_node": rhs_node,
        "layout": layout,
        "alpha": float(alpha),
        "beta": float(beta),
        "out_dtype": out_dt,
        "acc_dtype": torch.float32,
        "allow_tf32": _allow_tf32_for_matmul() if lhs_dt == torch.float32 else False,
    }


class CubeCLTemplateBuffer(ir.TemplateBuffer):
    """Concrete CubeCL template buffer carrying a finalized ``CubeCLMatmulTemplateCaller``."""

    def __init__(
        self,
        layout: ir.Layout,
        inputs: list[ir.IRNode],
        caller: CubeCLMatmulTemplateCaller,
    ) -> None:
        super().__init__(
            layout=layout,
            inputs=inputs,
            make_kernel_render=caller.get_make_kernel_render(),
        )
        self.caller = caller
        self.allow_prologue_fusion = False

    def get_allowed_prologue_inps(self) -> OrderedSet[str]:
        return OrderedSet()


class CubeCLMatmulTemplateCaller(ir.ChoiceCaller):
    """Deferred metadata-only ChoiceCaller for CubeCL matmul & fused-epilogue templates.

    Construction performs zero NVRTC compilation and zero GPU benchmarking.
    Actual candidate ranking/benchmarking and kernel compilation happen only
    once ``Scheduler`` resolves whether downstream epilogues fuse.
    """

    is_cubecl_template: bool = True
    supports_epilogue_fusion: bool = True

    def __init__(
        self,
        *,
        op_name: str,
        inp_node: ir.IRNode | None,
        lhs_node: ir.IRNode,
        rhs_node: ir.IRNode,
        layout: ir.Layout,
        alpha: float = 1.0,
        beta: float = 0.0,
        out_dtype: torch.dtype,
        acc_dtype: torch.dtype = torch.float32,
        allow_tf32: bool = False,
        candidate_name: str | None = None,
    ) -> None:
        input_nodes = (
            [inp_node, lhs_node, rhs_node]
            if inp_node is not None
            else [lhs_node, rhs_node]
        )
        name = f"cubecl_{op_name}" + (f"_{candidate_name}" if candidate_name else "")
        super().__init__(
            name=name,
            input_nodes=input_nodes,
            layout=layout,
            description=f"CubeK {op_name} ({candidate_name or 'analytical'})",
        )
        self.op_name = op_name
        self.inp_node = inp_node
        self.lhs_node = lhs_node
        self.rhs_node = rhs_node
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.out_dtype = out_dtype
        self.acc_dtype = acc_dtype
        self.allow_tf32 = bool(allow_tf32)
        self.candidate_name = candidate_name

    def with_candidate(self, candidate_name: str | None) -> CubeCLMatmulTemplateCaller:
        return CubeCLMatmulTemplateCaller(
            op_name=self.op_name,
            inp_node=self.inp_node,
            lhs_node=self.lhs_node,
            rhs_node=self.rhs_node,
            layout=self.layout,
            alpha=self.alpha,
            beta=self.beta,
            out_dtype=self.out_dtype,
            acc_dtype=self.acc_dtype,
            allow_tf32=self.allow_tf32,
            candidate_name=candidate_name,
        )

    def get_make_kernel_render(self):
        caller = self

        def _make_render(output_node, hint_override=None):
            return caller, None

        return _make_render

    def output_node(self) -> ir.TensorBox:
        return ir.TensorBox.create(
            CubeCLTemplateBuffer(
                layout=self.layout,
                inputs=list(self.input_nodes),
                caller=self,
            )
        )

    def hash_key(self) -> str:
        payload = {
            "backend": "cubecl_matmul",
            "op": self.op_name,
            "lhs": [
                str(self.lhs_node.get_size()),
                str(self.lhs_node.get_stride()),
                str(self.lhs_node.get_dtype()),
            ],
            "rhs": [
                str(self.rhs_node.get_size()),
                str(self.rhs_node.get_stride()),
                str(self.rhs_node.get_dtype()),
            ],
            "inp": [
                str(self.inp_node.get_size()),
                str(self.inp_node.get_stride()),
                str(self.inp_node.get_dtype()),
            ]
            if self.inp_node is not None
            else None,
            "out": [
                str(self.layout.size),
                str(self.layout.stride),
                str(self.out_dtype),
            ],
            "alpha": self.alpha,
            "beta": self.beta,
            "allow_tf32": self.allow_tf32,
            "candidate": self.candidate_name,
        }
        return (
            "cubecl_mm:"
            + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
                :24
            ]
        )

    def info_dict(self) -> dict[str, Any]:
        return {
            "backend": "cubecl",
            "op": self.op_name,
            "candidate": self.candidate_name or "analytical",
            "allow_tf32": self.allow_tf32,
        }

    def call_name(self) -> str:
        return self.name

    def benchmark(self, *args, out) -> float:
        # Used only if Inductor directly benchmarks standalone ChoiceCallers.
        lhs, rhs = (
            (args[1], args[2]) if self.inp_node is not None else (args[0], args[1])
        )
        runner = compile_matmul_template(
            op_name=self.op_name,
            device_index=out.device.index,
            out_dtype=self.out_dtype,
            acc_dtype=self.acc_dtype,
            allow_tf32=self.allow_tf32,
            candidate_name=self.candidate_name,
            numerics=Numerics(
                fp_contract=not config.emulate_precision_casts,
                exact_division=config.eager_numerics.division_rounding,
            ),
        )
        from cubecl_torch.inductor.matmul_runtime import benchmark_cuda_callable_ms

        return benchmark_cuda_callable_ms(
            lambda: runner(lhs, rhs, out), device_index=out.device.index
        )


def maybe_make_cubecl_matmul_caller(
    op_name: str,
    kernel_inputs: Any,
    layout: ir.Layout,
) -> CubeCLMatmulTemplateCaller | None:
    """Return a metadata-only ``CubeCLMatmulTemplateCaller`` if legal, else None."""
    ok, meta = _is_legal_cubecl_matmul(op_name, kernel_inputs, layout)
    if not ok or meta is None:
        return None
    return CubeCLMatmulTemplateCaller(**meta)


def _get_cubecl_and_extern_callers(
    multi_node: ir.MultiTemplateBuffer,
) -> tuple[CubeCLMatmulTemplateCaller | None, ExternKernelCaller | None]:
    cubecl_caller = None
    extern_caller = None
    for c in multi_node.choices:
        if is_cubecl_template_caller(c) and cubecl_caller is None:
            cubecl_caller = c
        elif isinstance(c, ExternKernelCaller) and extern_caller is None:
            extern_caller = c
    return cubecl_caller, extern_caller


def _matmul_dims_hints(
    caller: CubeCLMatmulTemplateCaller,
) -> tuple[int, int, int, int]:
    lhs_h = _shape_hints(caller.lhs_node.get_size())
    rhs_h = _shape_hints(caller.rhs_node.get_size())
    if len(lhs_h) == 3:
        return max(lhs_h[0], rhs_h[0]), lhs_h[1], rhs_h[2], lhs_h[2]
    return 1, lhs_h[0], rhs_h[1], lhs_h[1]


def should_use_cubecl_standalone_default(
    caller: CubeCLMatmulTemplateCaller,
) -> bool:
    """Default-mode standalone policy: preserve cuBLAS (``ExternKernelOut``)
    unless explicitly forced; standalone CubeK selection is delegated to
    competitive ``max_autotune`` where top-K benchmarking guarantees no
    analytical-ranking regression against cuBLAS."""
    return bool(_FORCE_CUBECL_MATMUL_TEMPLATE.get())


def should_fuse_matmul_epilogue_default(
    caller: CubeCLMatmulTemplateCaller,
    epilogue_nodes: list[SchedulerNode],
) -> bool:
    """Default-mode analytical cost gate for fusing an epilogue into CubeK matmul.

    - In eager (non-CUDA-graph) execution, fusing saves a full intermediate
      write+read plus one Python/CUDA launch (~40-60 us on free-threaded 3.14t),
      delivering 1.15-1.6x end-to-end speedups on small/medium fused workloads.
    - When CUDA graphs are enabled (``config.triton.cudagraphs``), host launch
      overhead is amortized to ~0 so intrinsic GPU kernel time dominates; in
      that regime keep default mode conservative (proven small batched BMM
      wins) and defer general fusion decisions to ``max_autotune``.
    """
    if _FORCE_CUBECL_MATMUL_TEMPLATE.get():
        return True
    b, m, n, k = _matmul_dims_hints(caller)
    if b == 0 or m == 0 or n == 0 or k == 0:
        return False

    lhs_dt = caller.lhs_node.get_dtype()
    if lhs_dt == torch.float32 and not caller.allow_tf32:
        return False

    if config.triton.cudagraphs:
        # In CUDA-graph replay mode, only fuse in default mode where CubeK's
        # intrinsic GPU time matches or beats cuBLAS+epilogue without autotuning.
        return (
            b > 1
            and m <= 128
            and n <= 128
            and k <= 128
            and lhs_dt in (torch.float16, torch.bfloat16)
        )

    if m <= 16 and lhs_dt in (torch.float16, torch.bfloat16):
        return True

    out_bytes = _elem_bytes(caller.out_dtype)
    in_bytes = _elem_bytes(lhs_dt)
    flops = 2.0 * b * m * n * k
    peak_flops = 120e12 if lhs_dt in (torch.float16, torch.bfloat16) else 60e12
    mem_bw = 760e9
    gemm_bytes = b * (m * k + k * n) * in_bytes + b * m * n * out_bytes
    est_gemm_ns = max((flops / peak_flops) * 1e9, (gemm_bytes / mem_bw) * 1e9)
    saved_bytes = 2.0 * b * m * n * out_bytes
    est_saved_ns = (saved_bytes / mem_bw) * 1e9 + 12_000.0
    return est_saved_ns >= 0.14 * est_gemm_ns


def can_fuse_template_epilogue(
    template_node: BaseSchedulerNode,
    epilogue_node: BaseSchedulerNode,
) -> bool:
    """Validate whether ``epilogue_node`` can fuse into a CubeCL matmul template."""
    if not is_cubecl_template_node(template_node):
        return False
    if epilogue_node.is_template():
        return False

    tb = template_node.get_template_node()
    if tb is None:
        return False
    template_out_name = tb.get_name()
    template_numel = sympy.sympify(sympy.prod(tb.get_size()))
    template_device = tb.get_device()

    ep_nodes = list(epilogue_node.get_nodes())
    if not ep_nodes:
        return False

    existing_ep = [n for n in template_node.get_nodes() if not n.is_template()]
    all_ep = [*existing_ep, *ep_nodes]

    # Collect all external buffers touched by the combined epilogue.
    all_bufs: set[str] = set()
    for n in all_ep:
        if not isinstance(n, SchedulerNode):
            return False
        if n.get_device() != template_device:
            return False
        if n.is_reduction() or admission._is_scan_node(n) or admission._is_sort_node(n):
            return False
        if n.group != (template_device, (template_numel, 1)):
            return False
        # Epilogue nodes must pass standard pointwise admission.
        if admission.node_reason(n) is not None:
            return False
        # Reject effects/ops unsupported inside RecordedWriteDestination.
        methods = admission.call_methods(n)
        if (
            n._body.indirect_vars
            or n._body.subblocks
            or admission._node_has_atomic_add(n)
            or (methods & admission.RNG_OPS)
            or "bucketize" in methods
        ):
            return False
        # Reject FP8 storage/ops and 0-d CPU unspec scalar_value reads in matmul
        # epilogues (runtime float64 scalars stay in standalone CubeCL kernels).
        if admission._node_uses_fp8(n):
            return False
        for dep in n.read_writes.reads | n.read_writes.writes:
            if not hasattr(dep, "name"):
                continue
            if V.graph.is_unspec_arg(dep.name) or admission.scalar_input(dep.name):
                return False
            real_name = admission._real_buffer_name(dep.name, n)
            if real_name != template_out_name:
                if V.graph.get_dtype(real_name) not in admission.VALUES:
                    return False
                all_bufs.add(real_name)

        # Verify every read of the template output buffer is identity-indexed
        # along the flattened row-major domain (never transposed/reindexed).
        # Note: `MemoryDep.index` is expressed in `dep.var_names` (`d0, d1, ...`)
        # with extents `dep.size`, not `n._body.iter_vars` (`p0, p1, ...`).
        for dep in n.read_writes.reads:
            if isinstance(dep, MemoryDep) and dep.name == template_out_name:
                dep_vars = tuple(dep.var_names)
                dep_sizes = tuple(dep.size)
                if len(dep_vars) != len(dep_sizes):
                    return False
                expected_idx = sympy.S.Zero
                stride = sympy.S.One
                for var, sz in zip(
                    reversed(dep_vars), reversed(dep_sizes), strict=True
                ):
                    expected_idx = expected_idx + var * stride
                    stride = stride * sz
                if not V.graph.sizevars.statically_known_equals(
                    sympy.sympify(dep.index), expected_idx
                ):
                    return False

    # Reserve 2 buffer slots for lhs/rhs (plus 1 for addmm/baddbmm inp + template_out).
    if len(all_bufs) + 4 > MAX_BUFFERS:
        return False

    # Reject if any epilogue write aliases lhs or rhs (data race).
    caller = _extract_caller(tb)
    if caller is not None:
        mat_in_names = {
            caller.lhs_node.get_name(),
            caller.rhs_node.get_name(),
        }
        sched = getattr(V.graph, "scheduler", None)
        mut = getattr(sched, "mutation_real_name", None) or {}
        mat_reals = {mut.get(nm, nm) for nm in mat_in_names}
        for n in all_ep:
            for dep in n.read_writes.writes:
                if hasattr(dep, "name"):
                    w_real = admission._real_buffer_name(dep.name, n)
                    if w_real in mat_reals:
                        return False

    return True


def _extract_caller(tb: Any) -> CubeCLMatmulTemplateCaller | None:
    if isinstance(tb, CubeCLTemplateBuffer):
        return tb.caller
    if isinstance(tb, ir.MultiTemplateBuffer):
        if is_cubecl_template_caller(tb._render_caller):
            return tb._render_caller
        cubecl_c, _ = _get_cubecl_and_extern_callers(tb)
        return cubecl_c
    return None


def _right_aligned_broadcast_indices(
    inp_size: list[sympy.Expr] | tuple[sympy.Expr, ...],
    out_indices: list[sympy.Expr],
) -> list[sympy.Expr]:
    """Map output multi-index to right-aligned broadcast indices for ``inp_size``."""
    rank_in = len(inp_size)
    if rank_in == 0:
        return []
    rank_out = len(out_indices)
    offset = rank_out - rank_in
    if offset < 0:
        raise UnsupportedCubeCL(
            f"addmm/baddbmm input rank {rank_in} exceeds output rank {rank_out}"
        )
    sv = V.graph.sizevars
    result = []
    for i, dim in enumerate(inp_size):
        if sv.statically_known_equals(dim, 1):
            result.append(sympy.S.Zero)
        else:
            result.append(out_indices[offset + i])
    return result


class CubeCLTemplateKernel(CubeCLKernel):
    """Records a CubeCL matmul's manual epilogue + fused downstream pointwise ops.

    Inherits ``CubeCLKernel`` so every downstream op reuses ``CubeCLOps``,
    ``precision.py``, ``removed_buffers``, ``inplace_buffers``, and
    ``codegen_kernel`` validation.
    """

    def __init__(
        self,
        tiling: dict[str, sympy.Expr],
        *,
        features: SIMDKernelFeatures,
        caller: CubeCLMatmulTemplateCaller,
        template_out_name: str,
        template_out_layout: ir.Layout,
        has_epilogue_fusion: bool,
    ) -> None:
        self._caller = caller
        self._template_out_name = template_out_name
        self._template_out_layout = template_out_layout
        self._has_epilogue_fusion = bool(has_epilogue_fusion)
        self._template_out_value: CubeCLValue | None = None
        self._post_addmm_id: str | None = None
        self._bias_scaled_id: str | None = None
        self.zero_k_descriptor: dict[str, Any] | None = None
        super().__init__(tiling, features=features)
        # Gate Inductor's dead-intermediate reuse (`decide_inplace_update`) off so
        # a removed template output buffer (`buf0`) is never reused as an epilogue
        # output target; user-visible in-place mutations (e.g. `res.add_(...)`)
        # still lower via `mutation_real_name` into unified `read_write` slots.
        self.mutations = None

    def load(self, name, index):
        if name == self._template_out_name and self._template_out_value is not None:
            return self._template_out_value
        return super().load(name, index)

    def record_template_output(
        self,
        *,
        keep_template_store: bool,
    ) -> None:
        """Emit ``addmm``/``baddbmm`` + exact Inductor ``store_output`` rounding boundary."""
        caller = self._caller
        acc_dt = caller.acc_dtype
        out_dt = caller.out_dtype
        out_sizes = list(self._template_out_layout.size)

        # Synthetic SSA input fed by `RecordedWriteDestination::serve::<E, V>`
        # (E = acc_elem = float32).
        v_acc = CubeCLValue("v_acc", ValueRanges.unknown(), dtype=acc_dt, shape=())
        v_acc.semantic_dtype = acc_dt

        # Construct multi-dimensional output coordinates from flat range tree x0.
        x_var = self.range_trees[0].index_sym()
        index_symbols = self._unflatten_index(x_var, out_sizes)

        val = v_acc
        if caller.op_name in ("addmm", "baddbmm"):
            from torch._inductor.virtualized import OpsValue

            if caller.alpha != 1.0:
                alpha_c = CubeCLOps.constant(caller.alpha, acc_dt)
                val = self.operation("mul", val, alpha_c)
            if caller.beta != 0.0 and caller.inp_node is not None:
                inp_indices = _right_aligned_broadcast_indices(
                    caller.inp_node.get_size(), index_symbols
                )
                bias_raw = caller.inp_node.make_loader()(inp_indices)
                bias_val = (
                    bias_raw.value if isinstance(bias_raw, OpsValue) else bias_raw
                )
                bias_acc = self.convert(bias_val, acc_dt, semantic=acc_dt)
                if caller.beta != 1.0:
                    beta_c = CubeCLOps.constant(caller.beta, acc_dt)
                    bias_acc = self.operation("mul", bias_acc, beta_c)
                self._bias_scaled_id = bias_acc.ssa
                val = self.operation("add", val, bias_acc)
            self._post_addmm_id = val.ssa

        # Exact Inductor `store_output` rounding boundary (select_algorithm.py:1683):
        # ALWAYS round acc -> out_dtype -> compute_dtype after manual addmm/baddbmm
        # and before any downstream fused epilogue ops, regardless of
        # `config.emulate_precision_casts`.
        if acc_dt != out_dt and self._has_epilogue_fusion:
            rounded = self.convert(val, out_dt, semantic=out_dt)
            val = self.convert(rounded, get_computation_dtype(out_dt), semantic=out_dt)
        else:
            val = self.convert(val, get_computation_dtype(out_dt), semantic=out_dt)

        self._template_out_value = val
        self.cse.store_cache[self._template_out_name] = val

        if keep_template_store:
            out_index = self._template_out_layout.make_indexer()(index_symbols)
            self.store(self._template_out_name, out_index, val)

    @staticmethod
    def _unflatten_index(
        x_var: sympy.Expr, sizes: list[sympy.Expr]
    ) -> list[sympy.Expr]:
        from torch.utils._sympy.functions import FloorDiv, ModularIndexing

        rank = len(sizes)
        if rank == 1:
            return [x_var]
        coords: list[sympy.Expr] = []
        stride = sympy.S.One
        for i in range(rank - 1, -1, -1):
            dim = sizes[i]
            if i == 0:
                coords.append(FloorDiv(x_var, stride) if stride != 1 else x_var)
            else:
                coords.append(ModularIndexing(x_var, stride, dim))
            stride = stride * dim
        coords.reverse()
        return coords

    def build_zero_k_descriptor(self) -> dict[str, Any]:
        """Build a valid schema-4 pointwise descriptor for runtime ``K == 0``.

        Replaces ``v_acc`` with exact ``0.0`` (and for ``addmm``/``baddbmm``,
        bypasses ``alpha * v_acc`` completely so ``beta == 0`` yields ``0.0``
        without reading ``self`` and ``beta != 0`` yields exact ``beta * self``
        without ``alpha * 0`` contamination), preserving the exact rounding
        boundary, buffers, scalars, and every downstream fused epilogue op.
        """
        acc_str = DTYPES[self._caller.acc_dtype]
        base_ops = list(self.descriptor["ops"])
        if (
            self._caller.op_name in ("addmm", "baddbmm")
            and self._post_addmm_id
            and self._post_addmm_id != "v_acc"
        ):
            post_id = self._post_addmm_id
            if self._caller.beta == 0.0:
                # Replace post_addmm_id with exact 0.0 and drop ops that read v_acc.
                v_acc_derived = {"v_acc"}
                new_ops = []
                for op in base_ops:
                    oid = op.get("id")
                    if oid == post_id:
                        new_ops.append(
                            {
                                "id": post_id,
                                "op": "constant",
                                "args": [],
                                "dtype": acc_str,
                                "semantic_dtype": acc_str,
                                "value": 0.0,
                            }
                        )
                    elif any(a in v_acc_derived for a in op.get("args", ())):
                        if oid:
                            v_acc_derived.add(oid)
                        continue
                    else:
                        new_ops.append(op)
                zero_ops = new_ops
            else:
                bias_id = self._bias_scaled_id
                assert bias_id is not None
                # Drop any op consuming v_acc and rewrite post_addmm_id -> bias_id.
                v_acc_derived = {"v_acc"}
                new_ops = []
                for op in base_ops:
                    oid = op.get("id")
                    args = op.get("args", ())
                    if oid == post_id:
                        # Emit identity cast from bias_id to post_id.
                        new_ops.append(
                            {
                                "id": post_id,
                                "op": "cast",
                                "args": [bias_id],
                                "dtype": op["dtype"],
                                "semantic_dtype": op["semantic_dtype"],
                            }
                        )
                        continue
                    if any(a in v_acc_derived for a in args):
                        if oid:
                            v_acc_derived.add(oid)
                        continue
                    new_ops.append(op)
                zero_ops = new_ops
        else:
            zero_ops = [
                {
                    "id": "v_acc",
                    "op": "constant",
                    "args": [],
                    "dtype": acc_str,
                    "semantic_dtype": acc_str,
                    "value": 0.0,
                },
                *base_ops,
            ]

        return {
            "schema": 4,
            "index_dtype": "int64",
            "numel": self.descriptor["numel"],
            "scalars": list(self.descriptor["scalars"]),
            "buffers": list(self.descriptor["buffers"]),
            "ops": zero_ops,
            "effects": {"rng": None, "mutation": False},
        }


def _build_fused_matmul_kernel(
    scheduling: Any,
    template_node: BaseSchedulerNode,
    epilogue_nodes: list[SchedulerNode],
    caller: CubeCLMatmulTemplateCaller,
    *,
    allow_inplace: bool = True,
) -> CubeCLTemplateKernel:
    """Record a matmul's manual + fused pointwise epilogue into a ``CubeCLTemplateKernel``."""
    tb = template_node.get_template_node()
    assert tb is not None
    template_out_name = tb.get_name()
    template_out_layout = tb.get_layout()
    template_numel = sympy.sympify(sympy.prod(template_out_layout.size))
    has_epilogue_fusion = bool(epilogue_nodes)

    fused_node_names = OrderedSet(
        [template_node.get_name(), *(n.get_name() for n in epilogue_nodes)]
    )
    can_remove_template_out = has_epilogue_fusion and (
        V.graph.scheduler.can_buffer_be_removed_through_fusion(
            template_out_name, fused_node_names
        )
    )

    if epilogue_nodes:
        features = SIMDKernelFeatures(epilogue_nodes, template_numel, sympy.S.One)
    else:
        features = SIMDKernelFeatures([], template_numel, sympy.S.One)

    kernel = CubeCLTemplateKernel(
        {"x": template_numel},
        features=features,
        caller=caller,
        template_out_name=template_out_name,
        template_out_layout=template_out_layout,
        has_epilogue_fusion=has_epilogue_fusion,
    )
    if can_remove_template_out:
        kernel.removed_buffers.add(template_out_name)

    with kernel:
        if epilogue_nodes:
            all_indexing: dict[Any, None] = {}
            for node in epilogue_nodes:
                if allow_inplace:
                    node.decide_inplace_update()
                index_vars = kernel.split_and_set_ranges(node.get_ranges())
                all_indexing.update(
                    dict.fromkeys(node._body.indexing_from_args(index_vars).values())
                )
            kernel.finalize_indexing(all_indexing.keys())
        else:
            kernel.finalize_indexing([])

        kernel.record_template_output(keep_template_store=not can_remove_template_out)

        if epilogue_nodes:
            from torch._inductor.codegen.simd import (
                convert_index_expr_to_value_expr,
                indexing_dtype_strength_reduction,
            )

            for node in epilogue_nodes:
                indexing_dtype_strength_reduction(node._body)
                convert_index_expr_to_value_expr(node._body)
                index_vars = kernel.split_and_set_ranges(node.get_ranges())
                node.codegen(index_vars)

            # Remove dead intermediate epilogue buffers consumed only inside this fusion.
            for node in epilogue_nodes:
                for buf in node.get_outputs():
                    bname = buf.get_name()
                    if V.graph.scheduler.can_buffer_be_removed_through_fusion(
                        bname, fused_node_names
                    ):
                        kernel.removed_buffers.add(bname)

        kernel.codegen_kernel()
        kernel.zero_k_descriptor = kernel.build_zero_k_descriptor()

    return kernel


def _build_standalone_epilogue_kernel(
    scheduling: Any,
    epilogue_nodes: list[SchedulerNode],
) -> tuple[dict[str, Any], list[str], list[Any]]:
    """Build a standalone schema-4 CubeCL pointwise descriptor for ``epilogue_nodes``.

    Used during ``max_autotune`` to benchmark the true competing baseline:
    ``ExternKernelOut`` (cuBLAS) + compiled CubeCL epilogue kernel.
    """
    numel = sympy.sympify(epilogue_nodes[0].group[1][0])
    features = SIMDKernelFeatures(epilogue_nodes, numel, sympy.S.One)
    kernel = CubeCLKernel({"x": numel}, features=features)
    with kernel:
        scheduling.codegen_node_schedule_with_kernel(epilogue_nodes, kernel)
        # Mark internal intermediates removable within epilogue_nodes.
        ep_names = OrderedSet(n.get_name() for n in epilogue_nodes)
        for node in epilogue_nodes:
            for buf in node.get_outputs():
                bname = buf.get_name()
                if V.graph.scheduler.can_buffer_be_removed_through_fusion(
                    bname, ep_names
                ):
                    kernel.removed_buffers.add(bname)
        kernel.codegen_kernel()
    return kernel.descriptor, list(kernel.buffer_names), list(kernel.runtime_symbols)


def _eval_symbol_hints(symbols: list[Any]) -> tuple[int, ...]:
    return tuple(_int_hint(s, 1) for s in symbols)


def _make_baseline_matmul_fn(
    caller: CubeCLMatmulTemplateCaller,
    device_index: int,
    *,
    epilogue_descriptor: dict[str, Any] | None = None,
    epilogue_buf_names: list[str] | None = None,
    epilogue_symbols: list[Any] | None = None,
    template_out_name: str | None = None,
    numerics: Numerics | None = None,
):
    """Build a GPU callable executing cuBLAS (+ compiled CubeCL epilogue if present)."""
    dev = torch.device("cuda", device_index)
    bias_t = None
    if caller.inp_node is not None and caller.beta != 0.0:
        bias_shape = _shape_hints(caller.inp_node.get_size())
        bias_t = (
            torch.randn(bias_shape, dtype=caller.inp_node.get_dtype(), device=dev) * 0.1
        )

    ep_kernel = None
    ep_scalars: tuple[int, ...] = ()
    ep_tensors_template: list[tuple[str, torch.Tensor]] = []
    if epilogue_descriptor is not None and epilogue_buf_names is not None:
        from cubecl_torch.inductor.tuning import compile_kernel

        ep_kernel = compile_kernel(
            epilogue_descriptor,
            device_index,
            policy="first_use",
            numerics=numerics or Numerics(),
        )
        ep_scalars = _eval_symbol_hints(epilogue_symbols or [])
        for bname in epilogue_buf_names:
            if bname == template_out_name:
                ep_tensors_template.append((bname, torch.empty(0, device=dev)))
            else:
                buf = V.graph.get_buffer(bname)
                b_shape = _shape_hints(buf.get_size())
                b_dt = buf.get_dtype()
                if b_dt == torch.bool:
                    t = torch.randint(0, 2, b_shape, dtype=torch.bool, device=dev)
                elif b_dt.is_floating_point:
                    t = torch.randn(b_shape, dtype=b_dt, device=dev) * 0.1
                else:
                    t = torch.zeros(b_shape, dtype=b_dt, device=dev)
                ep_tensors_template.append((bname, t))

    def _run(lhs: torch.Tensor, rhs: torch.Tensor, out: torch.Tensor) -> None:
        if caller.op_name == "mm":
            if out.dtype == lhs.dtype:
                torch.mm(lhs, rhs, out=out)
            else:
                torch.ops.aten.mm.dtype_out(lhs, rhs, out_dtype=out.dtype, out=out)
        elif caller.op_name == "bmm":
            if out.dtype == lhs.dtype:
                torch.bmm(lhs, rhs, out=out)
            else:
                torch.ops.aten.bmm.dtype_out(lhs, rhs, out_dtype=out.dtype, out=out)
        elif caller.op_name == "addmm":
            assert bias_t is not None or caller.beta == 0.0
            if caller.beta == 0.0:
                torch.mm(lhs, rhs, out=out)
                if caller.alpha != 1.0:
                    out.mul_(caller.alpha)
            else:
                torch.addmm(
                    bias_t,
                    lhs,
                    rhs,
                    beta=caller.beta,
                    alpha=caller.alpha,
                    out=out,
                )
        else:
            if caller.beta == 0.0:
                torch.bmm(lhs, rhs, out=out)
                if caller.alpha != 1.0:
                    out.mul_(caller.alpha)
            else:
                torch.baddbmm(
                    bias_t,
                    lhs,
                    rhs,
                    beta=caller.beta,
                    alpha=caller.alpha,
                    out=out,
                )
        if ep_kernel is not None:
            args = [
                out if bname == template_out_name else tensor
                for bname, tensor in ep_tensors_template
            ]
            ep_kernel(ep_scalars, *args)

    return _run


def _allocate_epilogue_bench_tensors(
    buf_names: list[str],
    device: torch.device,
) -> list[torch.Tensor]:
    # Reuse the same tensor when a buffer name repeats (in-place aliased epilogue)
    # so max_autotune benchmarks the true aliased kernel ABI.
    by_name: dict[str, torch.Tensor] = {}
    tensors: list[torch.Tensor] = []
    for bname in buf_names:
        existing = by_name.get(bname)
        if existing is not None:
            tensors.append(existing)
            continue
        buf = V.graph.get_buffer(bname)
        shape = _shape_hints(buf.get_size())
        dt = buf.get_dtype()
        if dt == torch.bool:
            t = torch.randint(0, 2, shape, dtype=torch.bool, device=device)
        elif dt.is_floating_point:
            t = torch.randn(shape, dtype=dt, device=device) * 0.1
        else:
            t = torch.zeros(shape, dtype=dt, device=device)
        by_name[bname] = t
        tensors.append(t)
    return tensors


def decide_template_fusion(
    scheduling: Any,
    scheduler: Any,
    node1: BaseSchedulerNode,
    node2: BaseSchedulerNode,
    multi_node: ir.MultiTemplateBuffer,
) -> FusionResult:
    """Deferred downstream-fusion-aware decision for CubeCL ``MultiTemplateBuffer``."""
    # Prologue fusion is explicitly deferred out of 4x9.14.
    if node1.get_template_node() is not multi_node:
        return FusionResult.fuse(False)

    if (
        config.test_configs.force_extern_kernel_in_multi_template
        or scheduler._has_layout_conflict_for_template(multi_node)
    ):
        return FusionResult.fuse(False)

    if not can_fuse_template_epilogue(node1, node2):
        return FusionResult.fuse(False)

    cubecl_caller, _extern_caller = _get_cubecl_and_extern_callers(multi_node)
    if cubecl_caller is None:
        return FusionResult.fuse(False)

    existing_ep = [n for n in node1.get_nodes() if not n.is_template()]
    epilogue_nodes = [*existing_ep, *node2.get_nodes()]
    template_snode = next(n for n in node1.get_nodes() if n.is_template())

    is_autotune = bool(config.max_autotune or config.max_autotune_gemm)
    if not is_autotune:
        if not should_fuse_matmul_epilogue_default(cubecl_caller, epilogue_nodes):
            return FusionResult.fuse(False)
        multi_node.finalize_as_cubecl_caller(cubecl_caller)
        TRACE.append(
            {
                "event": "matmul_template_fusion",
                "mode": "default",
                "op": cubecl_caller.op_name,
                "decision": "fuse",
                "template": multi_node.get_name(),
                "epilogue": [n.get_name() for n in epilogue_nodes],
            }
        )
        return FusionResult.fuse(True)

    # Competitive `max_autotune` mode: benchmark top-K analytically shortlisted
    # fused CubeK candidates directly against cuBLAS + compiled CubeCL epilogue.
    b, m, n, k = _matmul_dims_hints(cubecl_caller)
    if b == 0 or m == 0 or n == 0 or k == 0:
        return FusionResult.fuse(False)

    device = multi_node.get_device()
    device_index = device.index
    numerics = Numerics(
        fp_contract=not config.emulate_precision_casts,
        exact_division=config.eager_numerics.division_rounding,
    )
    try:
        # During Scheduler.fuse_nodes, V.graph.current_device is unset; bind it
        # while recording descriptors for competitive max_autotune benchmarking.
        with V.graph.set_current_device(device):
            fused_kernel = _build_fused_matmul_kernel(
                scheduling,
                template_snode,
                epilogue_nodes,
                cubecl_caller,
                allow_inplace=False,
            )
            ep_desc, ep_bufs, ep_syms = _build_standalone_epilogue_kernel(
                scheduling, epilogue_nodes
            )
    except Exception:  # noqa: BLE001 - reject fusion cleanly if recording fails
        return FusionResult.fuse(False)

    baseline_fn = _make_baseline_matmul_fn(
        cubecl_caller,
        device_index,
        epilogue_descriptor=ep_desc,
        epilogue_buf_names=ep_bufs,
        epilogue_symbols=ep_syms,
        template_out_name=multi_node.get_name(),
        numerics=numerics,
    )
    lhs_shape = _shape_hints(cubecl_caller.lhs_node.get_size())
    lhs_strides = _stride_hints(cubecl_caller.lhs_node.get_stride())
    rhs_shape = _shape_hints(cubecl_caller.rhs_node.get_size())
    rhs_strides = _stride_hints(cubecl_caller.rhs_node.get_stride())
    fused_scalars = _eval_symbol_hints(fused_kernel.runtime_symbols)
    fused_buf_names = list(fused_kernel.buffer_names)

    winner, best_ms, baseline_ms = autotune_matmul_candidates(
        device_index=device_index,
        op_name=cubecl_caller.op_name,
        lhs_shape=lhs_shape,
        lhs_strides=lhs_strides,
        rhs_shape=rhs_shape,
        rhs_strides=rhs_strides,
        lhs_dtype=cubecl_caller.lhs_node.get_dtype(),
        rhs_dtype=cubecl_caller.rhs_node.get_dtype(),
        out_dtype=cubecl_caller.out_dtype,
        acc_dtype=cubecl_caller.acc_dtype,
        allow_tf32=cubecl_caller.allow_tf32,
        numerics=numerics,
        baseline_fn=baseline_fn,
        epilogue_descriptor=fused_kernel.descriptor,
        epilogue_input_id="v_acc",
        epilogue_tensors_factory=lambda dev: _allocate_epilogue_bench_tensors(
            fused_buf_names, dev
        ),
        scalar_values=fused_scalars,
        budget=DEFAULT_MATMUL_SHORTLIST_BUDGET,
    )
    TRACE.append(
        {
            "event": "matmul_template_fusion",
            "mode": "max_autotune",
            "op": cubecl_caller.op_name,
            "decision": "fuse" if winner is not None else "extern_plus_epilogue",
            "candidate": winner,
            "best_cubecl_ms": best_ms,
            "baseline_ms": baseline_ms,
            "template": multi_node.get_name(),
            "epilogue": [n.get_name() for n in epilogue_nodes],
        }
    )
    if winner is None:
        return FusionResult.fuse(False)

    multi_node.finalize_as_cubecl_caller(cubecl_caller.with_candidate(winner))
    return FusionResult.fuse(True)


def finalize_cubecl_multi_template(
    scheduling: Any,
    scheduler: Any,
    node: SchedulerNode,
    multi_node: ir.MultiTemplateBuffer,
) -> ir.ChoiceCaller:
    """Resolve an unfused CubeCL ``MultiTemplateBuffer`` to CubeK or ``ExternKernelOut``."""
    cubecl_caller, extern_caller = _get_cubecl_and_extern_callers(multi_node)
    if extern_caller is None:
        assert cubecl_caller is not None
        return cubecl_caller
    if cubecl_caller is None:
        return extern_caller

    if (
        config.test_configs.force_extern_kernel_in_multi_template
        or scheduler._has_layout_conflict_for_template(multi_node)
    ):
        return extern_caller

    is_autotune = bool(config.max_autotune or config.max_autotune_gemm)
    if not is_autotune:
        if should_use_cubecl_standalone_default(cubecl_caller):
            return cubecl_caller
        return extern_caller

    # Competitive `max_autotune` standalone: benchmark top-K CubeK candidates
    # directly against cuBLAS (`ExternKernelOut`).
    b, m, n, k = _matmul_dims_hints(cubecl_caller)
    if b == 0 or m == 0 or n == 0 or k == 0:
        return extern_caller

    device_index = multi_node.get_device().index
    numerics = Numerics(
        fp_contract=not config.emulate_precision_casts,
        exact_division=config.eager_numerics.division_rounding,
    )
    baseline_fn = _make_baseline_matmul_fn(
        cubecl_caller,
        device_index,
        numerics=numerics,
    )
    lhs_shape = _shape_hints(cubecl_caller.lhs_node.get_size())
    lhs_strides = _stride_hints(cubecl_caller.lhs_node.get_stride())
    rhs_shape = _shape_hints(cubecl_caller.rhs_node.get_size())
    rhs_strides = _stride_hints(cubecl_caller.rhs_node.get_stride())

    if cubecl_caller.op_name in ("addmm", "baddbmm"):
        try:
            with V.graph.set_current_device(multi_node.get_device()):
                fused_kernel = _build_fused_matmul_kernel(
                    scheduling,
                    node,
                    [],
                    cubecl_caller,
                    allow_inplace=False,
                )
            ep_desc = fused_kernel.descriptor
            ep_buf_names = list(fused_kernel.buffer_names)
            ep_scalars = _eval_symbol_hints(fused_kernel.runtime_symbols)
        except Exception:  # noqa: BLE001
            return extern_caller
        winner, best_ms, baseline_ms = autotune_matmul_candidates(
            device_index=device_index,
            op_name=cubecl_caller.op_name,
            lhs_shape=lhs_shape,
            lhs_strides=lhs_strides,
            rhs_shape=rhs_shape,
            rhs_strides=rhs_strides,
            lhs_dtype=cubecl_caller.lhs_node.get_dtype(),
            rhs_dtype=cubecl_caller.rhs_node.get_dtype(),
            out_dtype=cubecl_caller.out_dtype,
            acc_dtype=cubecl_caller.acc_dtype,
            allow_tf32=cubecl_caller.allow_tf32,
            numerics=numerics,
            baseline_fn=baseline_fn,
            epilogue_descriptor=ep_desc,
            epilogue_input_id="v_acc",
            epilogue_tensors_factory=lambda dev: _allocate_epilogue_bench_tensors(
                ep_buf_names, dev
            ),
            scalar_values=ep_scalars,
            budget=DEFAULT_MATMUL_SHORTLIST_BUDGET,
        )
    else:
        winner, best_ms, baseline_ms = autotune_matmul_candidates(
            device_index=device_index,
            op_name=cubecl_caller.op_name,
            lhs_shape=lhs_shape,
            lhs_strides=lhs_strides,
            rhs_shape=rhs_shape,
            rhs_strides=rhs_strides,
            lhs_dtype=cubecl_caller.lhs_node.get_dtype(),
            rhs_dtype=cubecl_caller.rhs_node.get_dtype(),
            out_dtype=cubecl_caller.out_dtype,
            acc_dtype=cubecl_caller.acc_dtype,
            allow_tf32=cubecl_caller.allow_tf32,
            numerics=numerics,
            baseline_fn=baseline_fn,
            budget=DEFAULT_MATMUL_SHORTLIST_BUDGET,
        )

    TRACE.append(
        {
            "event": "matmul_template_standalone",
            "mode": "max_autotune",
            "op": cubecl_caller.op_name,
            "decision": "cubecl" if winner is not None else "extern",
            "candidate": winner,
            "best_cubecl_ms": best_ms,
            "baseline_ms": baseline_ms,
            "template": multi_node.get_name(),
        }
    )
    if winner is None:
        return extern_caller
    return cubecl_caller.with_candidate(winner)


def _codegen_tensor_ref(node: ir.IRNode) -> str:
    """Emit exact Python expression for a matmul input (preserving ReinterpretView)."""
    # Ensure any symbolic sizes/strides/offset in a ReinterpretView are computed.
    for expr in (*node.get_size(), *node.get_stride()):
        for sym in sorted(sympy.sympify(expr).free_symbols, key=str):
            V.graph.wrapper_code.ensure_size_computed(sym)
    layout = getattr(node, "layout", None)
    if layout is not None and hasattr(layout, "offset"):
        for sym in sorted(sympy.sympify(layout.offset).free_symbols, key=str):
            V.graph.wrapper_code.ensure_size_computed(sym)
    return V.graph.wrapper_code.val_to_arg_str(node)


def codegen_matmul_template(
    scheduling: Any,
    template_node: BaseSchedulerNode,
    epilogue_nodes: list[BaseSchedulerNode],
    prologue_nodes: list[BaseSchedulerNode],
) -> None:
    """Emit wrapper definition and call for a finalized CubeCL matmul template."""
    if prologue_nodes:
        raise UnsupportedCubeCL("prologue fusion into matmul templates is unsupported")
    tb = template_node.get_template_node()
    if tb is None or not is_cubecl_template_buffer(tb):
        raise UnsupportedCubeCL("non-CubeCL template kernels unsupported")
    caller = _extract_caller(tb)
    if caller is None:
        raise UnsupportedCubeCL("unfinalized CubeCL template buffer")

    wrapper = V.graph.wrapper_code
    device_index = tb.get_device().index
    numerics = Numerics(
        fp_contract=not config.emulate_precision_casts,
        exact_division=config.eager_numerics.division_rounding,
    )
    wrapper.add_import_once(
        "from cubecl_torch.inductor.matmul_runtime import compile_matmul_template as cubecl_compile_matmul"
    )
    wrapper.add_import_once("from cubecl_torch.compiler.nvrtc import Numerics")

    kernel_name = "cubecl_matmul_" + str(wrapper.next_kernel_suffix())
    node_schedule = [template_node, *epilogue_nodes]

    needs_epilogue_sink = bool(epilogue_nodes) or caller.op_name in ("addmm", "baddbmm")
    lhs_arg = _codegen_tensor_ref(caller.lhs_node)
    rhs_arg = _codegen_tensor_ref(caller.rhs_node)

    if not needs_epilogue_sink:
        # Pure standalone mm / bmm.
        template_node.mark_run()
        out_name = tb.get_name()
        wrapper.define_kernel(
            kernel_name,
            f"cubecl_compile_matmul("
            f"op_name={caller.op_name!r}, "
            f"device_index={device_index}, "
            f"out_dtype={DTYPES[caller.out_dtype]!r}, "
            f"acc_dtype={DTYPES[caller.acc_dtype]!r}, "
            f"allow_tf32={caller.allow_tf32!r}, "
            f"candidate_name={caller.candidate_name!r}, "
            f"numerics={numerics!r})",
        )
        scheduling.codegen_comment(node_schedule, kernel_name)
        wrapper.writeline(f"{kernel_name}({lhs_arg}, {rhs_arg}, {out_name})")
        scheduling.free_buffers_in_scheduler()
        return

    # Fused epilogue or addmm / baddbmm on RecordedWriteDestination.
    kernel = _build_fused_matmul_kernel(
        scheduling,
        template_node,
        list(epilogue_nodes),
        caller,
        allow_inplace=True,
    )
    with V.set_kernel_handler(kernel):
        template_node.mark_run()
        for node in epilogue_nodes:
            node.mark_run()

    wrapper.define_kernel(
        kernel_name,
        f"cubecl_compile_matmul("
        f"op_name={caller.op_name!r}, "
        f"device_index={device_index}, "
        f"out_dtype={DTYPES[caller.out_dtype]!r}, "
        f"acc_dtype={DTYPES[caller.acc_dtype]!r}, "
        f"allow_tf32={caller.allow_tf32!r}, "
        f"candidate_name={caller.candidate_name!r}, "
        f"numerics={numerics!r}, "
        f"epilogue_descriptor={kernel.descriptor!r}, "
        f"epilogue_input_id='v_acc', "
        f"zero_k_descriptor={kernel.zero_k_descriptor!r})",
    )
    scheduling.codegen_comment(node_schedule, kernel_name)

    for s in kernel.runtime_symbols:
        if not isinstance(s, str):
            for sym in sorted(sympy.sympify(s).free_symbols, key=str):
                wrapper.ensure_size_computed(sym)
    scalars = ", ".join(wrapper.codegen_sizevar(s) for s in kernel.runtime_symbols)
    scalars_tuple = f"({scalars}{',' if len(kernel.runtime_symbols) == 1 else ''})"
    buf_args = ", ".join(kernel.buffer_names)
    wrapper.writeline(
        f"{kernel_name}({lhs_arg}, {rhs_arg}, {scalars_tuple}, {buf_args})"
    )

    V.graph.removed_buffers |= kernel.removed_buffers
    V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
    scheduling.free_buffers_in_scheduler()
