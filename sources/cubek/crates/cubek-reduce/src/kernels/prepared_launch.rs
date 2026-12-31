//! Reusable prepared launchers for generic CubeK reductions ([`PreparedReduceLaunch`]
//! and [`PreparedReduceUnboundLaunch`]).
//!
//! Preparation delegates compiled kernel preparation and warm dispatch to the shared
//! [`CompiledComposeLaunch`] in `cubek-compose` and O(1) checked handle rebinding to
//! [`TileTensorTemplate`] in `cubecl-tile`. Subsequent warm launches rebind only runtime
//! buffer handles (and workspace handles for last-arrival hypercube reductions) without
//! repeating structural preparation, tile derivation, `KernelId` hashing, or server module
//! lookup.

use crate::PrepareLaunchError;
use crate::kernels::{
    PARTIALS, ReduceBinder, ReduceCandidate, ReduceRoutineProblem, ReduceTensors, ReduceWorkspace,
    ReduceWorkspaceCapacity, WORKSPACE_CHECKED_BY_PREPARE,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::server::{Handle, PreparedKernel};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Decline, DestinationLaunch, StoredTileOperand, TileOperand, Unbound};
use cubecl::tile::{Geometry, Launcher, TileSpec, TileTensorLaunch, TileTensorTemplate};
use cubek_compose::{
    CompileComposeError, CompiledComposeLaunch, CompiledHypercubeArgs, HypercubeMergeArgs,
    KernelOperandsLaunch, LaunchOperands, PreparedAtomicDestination, PreparedLaunch,
    PreparedTileDestination,
};
use cubek_std::Hardware;
use cubek_std::routine::Breakable;
use cubek_std::scope::Scope;
use std::sync::Arc;

fn map_compile_err(err: CompileComposeError) -> PrepareLaunchError {
    match err {
        CompileComposeError::Decline(d) => PrepareLaunchError::Declined(d),
        CompileComposeError::Server(s) => PrepareLaunchError::Server(s),
    }
}

fn rebind_atomic(
    template: &TileTensorTemplate,
    handle: Handle,
) -> Result<(TensorArg, usize, TileSpec), Decline> {
    let tensor = template.rebind_tensor_arg(handle, template.vector_size())?;
    Ok((tensor, template.vector_size(), template.spec().clone()))
}

/// Pre-derived workspace tile descriptors for last-arrival hypercube reductions.
#[derive(Clone, Debug)]
struct LastArrivalPrepared {
    partials: TileTensorTemplate,
    partial_indices: Option<TileTensorTemplate>,
    row_boxes: usize,
    part_count: u32,
    value_count: u32,
    accumulator: ElemType,
    required_partials: ReduceWorkspaceCapacity,
}

/// Shared non-atomic prepared kernel state backed by [`CompiledComposeLaunch`].
struct PreparedNonAtomicCore<I: TileOperand, O: DestinationLaunch> {
    compiled: CompiledComposeLaunch<O, I>,
    last_arrival: Option<LastArrivalPrepared>,
}

impl<I: TileOperand, O: DestinationLaunch> Clone for PreparedNonAtomicCore<I, O> {
    fn clone(&self) -> Self {
        Self {
            compiled: self.compiled.clone(),
            last_arrival: self.last_arrival.clone(),
        }
    }
}

impl<I: TileOperand, O: DestinationLaunch> core::fmt::Debug for PreparedNonAtomicCore<I, O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedNonAtomicCore")
            .field("compiled", &self.compiled)
            .finish()
    }
}

impl<I: TileOperand, O: DestinationLaunch> PreparedNonAtomicCore<I, O> {
    /// # Safety
    ///
    /// `buffer_in`, `unbound_in`, and `out` must uphold the prepared kernel's `CompilationArg` ABI
    /// and reference valid, aligned buffers covering the prepared geometry.
    unsafe fn launch_with_args(
        &self,
        client: &Client,
        buffer_in: Option<TileTensorLaunch>,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        indices: Option<TileTensorLaunch>,
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), Decline> {
        let (operands, merge) = match self.compiled.scope() {
            Scope::Unit | Scope::Plane | Scope::Cube | Scope::PlaneGroup(_) => {
                let operands = buffer_in
                    .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
                (operands, CompiledHypercubeArgs::with_aux0(indices))
            }
            Scope::Hypercube => {
                let Some(last) = &self.last_arrival else {
                    return Breakable::broken(WORKSPACE_CHECKED_BY_PREPARE);
                };
                let Some(ws) = workspace else {
                    return Err(Decline::Unserved {
                        why: "prepared last-arrival hypercube launch requires a workspace",
                    });
                };
                if !ws
                    .capacity_in(last.accumulator)
                    .holds(&last.required_partials)
                {
                    return Err(Decline::Unserved {
                        why: "prepared last-arrival workspace is smaller than required partials",
                    });
                }
                let partials = last.partials.rebind_handle(ws.partials.clone())?;
                let partial_indices = last
                    .partial_indices
                    .as_ref()
                    .map(|t| t.rebind_handle(ws.partial_indices.clone()))
                    .transpose()?;
                // SAFETY: `ws.capacity_in` above verified `ws.arrivals` covers `last.row_boxes`
                // u32 arrival counters.
                let arrivals =
                    unsafe { BufferArg::from_raw_parts(ws.arrivals.clone(), last.row_boxes) };
                let operands = buffer_in.map_or_else(
                    || KernelOperandsLaunch::two_u32_scalars(last.part_count, last.value_count),
                    |input| {
                        KernelOperandsLaunch::one_input_with_two_u32_scalars(
                            input,
                            last.part_count,
                            last.value_count,
                        )
                    },
                );
                let merge = CompiledHypercubeArgs {
                    aux_out0: indices,
                    aux_out1: partial_indices,
                    raw_outputs: None,
                    slots: Some(partials),
                    arrivals: Some(arrivals),
                };
                (operands, merge)
            }
            Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                return Err(Decline::Unserved {
                    why: "prepared reduce launch only supports Unit, Plane, Cube, and Hypercube scopes",
                });
            }
        };

        // SAFETY: preparation validated blueprint, tile boundaries, and shared memory; caller
        // upholds the prepared ABI and buffer validity contract, and workspace handles were
        // checked above.
        unsafe {
            self.compiled
                .launch(client, operands, unbound_in, out, merge)
        }
    }
}

/// Prepared state for the two-kernel atomic hypercube reduction (zeroing + atomic accumulation).
#[derive(Clone, Debug)]
struct PreparedAtomicCore {
    zero: CompiledComposeLaunch<PreparedTileDestination, StoredTileOperand>,
    zero_out: TileTensorTemplate,
    atomic: CompiledComposeLaunch<PreparedAtomicDestination, StoredTileOperand>,
    input: TileTensorTemplate,
    out: TileTensorTemplate,
}

#[derive(Clone, Debug)]
struct PreparedNonAtomicStored {
    core: PreparedNonAtomicCore<StoredTileOperand, PreparedTileDestination>,
    input: TileTensorTemplate,
    out: TileTensorTemplate,
    indices: Option<TileTensorTemplate>,
}

#[derive(Clone, Debug)]
enum PreparedReduceInner {
    NonAtomic(Box<PreparedNonAtomicStored>),
    Atomic(Box<PreparedAtomicCore>),
}

/// Reusable prepared launch for a stored-buffer [`ReduceCandidate`]
/// across all five reduce schedules (unit, plane, cube, last-arrival hypercube,
/// and zeroed atomic hypercube).
#[derive(Clone, Debug)]
pub struct PreparedReduceLaunch {
    inner: PreparedReduceInner,
}

impl PreparedReduceLaunch {
    /// Whether launching this prepared reduction requires a [`ReduceWorkspace`].
    pub fn requires_workspace(&self) -> bool {
        matches!(
            &self.inner,
            PreparedReduceInner::NonAtomic(stored) if stored.core.compiled.scope() == Scope::Hypercube
        )
    }

    /// Whether this prepared reduction uses the two-kernel zeroed atomic path.
    pub fn is_atomic(&self) -> bool {
        matches!(&self.inner, PreparedReduceInner::Atomic(_))
    }

    /// Whether the prepared kernel was compiled with `static_sizes` enabled.
    pub fn is_static_sizes(&self) -> bool {
        self.kernel().kernel_id().static_sizes().is_some()
    }

    /// The primary compiled [`PreparedKernel`].
    pub fn kernel(&self) -> &PreparedKernel {
        match &self.inner {
            PreparedReduceInner::NonAtomic(stored) => stored.core.compiled.kernel(),
            PreparedReduceInner::Atomic(atomic) => atomic.atomic.kernel(),
        }
    }

    /// The zeroing [`PreparedKernel`] when `self.is_atomic()` is true, or `None`.
    pub fn zero_kernel(&self) -> Option<&PreparedKernel> {
        match &self.inner {
            PreparedReduceInner::NonAtomic(_) => None,
            PreparedReduceInner::Atomic(atomic) => Some(atomic.zero.kernel()),
        }
    }

    /// Launches this prepared reduction against fresh runtime buffer `Handle`s
    /// (and optional `indices` / `workspace` handles) matching the prepared layout.
    pub fn launch(
        &self,
        client: &Client,
        input: Handle,
        out: Handle,
        indices: Option<Handle>,
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), Decline> {
        match &self.inner {
            PreparedReduceInner::NonAtomic(stored) => {
                let PreparedNonAtomicStored {
                    core,
                    input: in_spec,
                    out: out_spec,
                    indices: idx_spec,
                } = stored.as_ref();
                if indices.is_some() != idx_spec.is_some() {
                    return Err(Decline::Unserved {
                        why: "prepared reduce indices presence does not match prepared launch",
                    });
                }
                let in_arg = in_spec.rebind_handle(input)?;
                let out_arg = out_spec.rebind_handle(out)?;
                let idx_arg = match (idx_spec, indices) {
                    (Some(spec), Some(handle)) => Some(spec.rebind_handle(handle)?),
                    _ => None,
                };
                // SAFETY: `in_spec`, `out_spec`, and `idx_spec` rebind fresh `Handle`s using the
                // exact frozen shapes, strides, elements, vector widths, and `TileSpec`s that
                // `core.compiled` was prepared with, after verifying byte spans and alignment.
                unsafe {
                    core.launch_with_args(client, Some(in_arg), None, out_arg, idx_arg, workspace)
                }
            }
            PreparedReduceInner::Atomic(atomic) => {
                if indices.is_some() {
                    return Err(Decline::Unserved {
                        why: "atomic hypercube reduce does not write indices",
                    });
                }
                let zero_out = atomic.zero_out.rebind_handle(out.clone())?;
                let in_arg = atomic.input.rebind_handle(input)?;
                let out_arg = rebind_atomic(&atomic.out, out)?;
                // SAFETY: both compiled compose launches were prepared from validated blueprints;
                // zeroing executes on the same stream before atomic accumulation.
                unsafe {
                    atomic.zero.launch(
                        client,
                        KernelOperandsLaunch::empty(),
                        None,
                        zero_out,
                        CompiledHypercubeArgs::empty(),
                    )?;
                    atomic.atomic.launch(
                        client,
                        KernelOperandsLaunch::one_input(in_arg),
                        None,
                        out_arg,
                        CompiledHypercubeArgs::empty(),
                    )?;
                }
                Ok(())
            }
        }
    }
}

/// Reusable prepared launch for a fused (unbound input + unbound output)
/// [`ReduceCandidate`] over `I: TileOperand` and `O: DestinationLaunch`.
pub struct PreparedReduceUnboundLaunch<I: TileOperand, O: DestinationLaunch> {
    core: PreparedNonAtomicCore<I, O>,
    input_unbound: Unbound,
    input_spec: Arc<TileSpec>,
    output_unbound: Unbound,
    output_spec: Arc<TileSpec>,
}

impl<I: TileOperand, O: DestinationLaunch> Clone for PreparedReduceUnboundLaunch<I, O> {
    fn clone(&self) -> Self {
        Self {
            core: self.core.clone(),
            input_unbound: self.input_unbound.clone(),
            input_spec: Arc::clone(&self.input_spec),
            output_unbound: self.output_unbound.clone(),
            output_spec: Arc::clone(&self.output_spec),
        }
    }
}

impl<I: TileOperand, O: DestinationLaunch> core::fmt::Debug for PreparedReduceUnboundLaunch<I, O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedReduceUnboundLaunch")
            .field("core", &self.core)
            .finish()
    }
}

impl<I: TileOperand, O: DestinationLaunch> PreparedReduceUnboundLaunch<I, O> {
    /// Pre-derived unbound input tile specification and geometry.
    pub fn input_unbound(&self) -> &Unbound {
        &self.input_unbound
    }

    /// Shared `Arc<TileSpec>` for the unbound input (avoids cloning `TileSpec` per launch).
    pub fn input_spec(&self) -> &Arc<TileSpec> {
        &self.input_spec
    }

    /// Pre-derived unbound output tile specification and geometry.
    pub fn output_unbound(&self) -> &Unbound {
        &self.output_unbound
    }

    /// Shared `Arc<TileSpec>` for the unbound output (avoids cloning `TileSpec` per launch).
    pub fn output_spec(&self) -> &Arc<TileSpec> {
        &self.output_spec
    }

    /// Whether launching this prepared reduction requires a [`ReduceWorkspace`].
    pub fn requires_workspace(&self) -> bool {
        self.core.compiled.scope() == Scope::Hypercube
    }

    /// Whether the prepared kernel was compiled with `static_sizes` enabled.
    pub fn is_static_sizes(&self) -> bool {
        self.core.compiled.is_static_sizes()
    }

    /// The compiled [`PreparedKernel`].
    pub fn kernel(&self) -> &PreparedKernel {
        self.core.compiled.kernel()
    }

    /// Launches this prepared fused reduction with fresh runtime `input` and
    /// `output` operand arguments (and optional `workspace` for last-arrival
    /// hypercube).
    ///
    /// # Safety
    ///
    /// Warm prepared launches skip reconstructing and comparing `CompilationArg`s
    /// for generic `I::Arg` / `O::Arg` operands. The caller must guarantee that:
    /// - `input` and `output` produce the exact same compilation ABI as the
    ///   arguments passed to `prepare_launch_unbound_to`, and
    /// - every buffer referenced by `input` and `output` is valid, properly
    ///   aligned for its compiled vector width, and large enough for the
    ///   prepared geometry.
    pub unsafe fn launch(
        &self,
        client: &Client,
        input: <I::Arg as LaunchArg>::RuntimeArg,
        output: O::Operand,
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), Decline> {
        // SAFETY: caller upholds the prepared ABI and buffer validity contract above.
        unsafe {
            self.core
                .launch_with_args(client, None, Some(input), output, None, workspace)
        }
    }
}

// ---------------------------------------------------------------------------
// Internal preparation builders (called by ReduceCandidate)
// ---------------------------------------------------------------------------

fn partial_strides(problem: &ReduceRoutineProblem, partial_shape: &[usize]) -> Vec<usize> {
    let inner = match problem.lines_along() == crate::kernels::REDUCED {
        true => problem.axis,
        false => problem.contiguous.unwrap_or(partial_shape.len() - 1),
    };
    let mut strides = vec![0; partial_shape.len()];
    strides[inner] = 1;
    let mut stride = partial_shape[inner];
    for dim in (0..partial_shape.len()).rev().filter(|&dim| dim != inner) {
        strides[dim] = stride;
        stride *= partial_shape[dim];
    }
    strides
}

#[allow(clippy::too_many_arguments)]
fn prepare_non_atomic_core<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: Launcher,
    prepared: &PreparedLaunch,
    buffer_in: Option<TileTensorLaunch>,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: O::Operand,
    indices: Option<TileTensorLaunch>,
    workspace: Option<ReduceWorkspace>,
) -> Result<PreparedNonAtomicCore<I, O>, PrepareLaunchError> {
    let scope = prepared.blueprint().scope();
    let output_width_count = prepared.width();
    let compiled_elements = problem.compiled_compose_elements();

    let (operands, merge, last_arrival) = match scope {
        Scope::Unit | Scope::Plane | Scope::Cube | Scope::PlaneGroup(_) => {
            let operands =
                buffer_in.map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
            let merge = HypercubeMergeArgs {
                aux_out0: indices,
                ..HypercubeMergeArgs::empty()
            };
            (operands, merge, None)
        }
        Scope::Hypercube => {
            let Some(workspace) = workspace else {
                let broken: Result<(), Decline> = Breakable::broken(WORKSPACE_CHECKED_BY_PREPARE);
                return Err(broken.unwrap_err().into());
            };
            if !workspace
                .arrivals
                .offset_start
                .unwrap_or(0)
                .is_multiple_of(size_of::<u32>() as u64)
            {
                let broken: Result<(), Decline> =
                    Breakable::broken("reduce workspace arrivals start on a 4-byte boundary");
                return Err(broken.unwrap_err().into());
            }
            let lane_count = output_width_count;
            let part_count = problem
                .reduced_extent()
                .div_ceil(ReduceBinder::part_len(prepared)) as u32;
            let value_count = problem.reduced_extent() as u32;
            let partial_count = prepared.concrete_space().extent(PARTIALS);
            let partial_shape = problem.shape_with_reduced_count(partial_count);
            let partial_strides = partial_strides(problem, &partial_shape);
            let partial_value_count: usize = partial_shape.iter().product();
            let counter = ElemType::UInt(UIntKind::U32);
            let row_boxes = problem.row_box_count_at_lane_count(lane_count);

            let partials_handle = TensorHandle::new(
                workspace.partials,
                partial_shape.clone(),
                partial_strides.clone(),
                problem.elements.accumulator,
            );
            let partials_bound = ReduceBinder::bind_at(
                &launcher,
                problem,
                partials_handle.binding(),
                PARTIALS,
                problem.elements.accumulator,
                lane_count,
            )?;
            let (partials_prep, partials_arg) =
                TileTensorTemplate::from_bound(partials_bound, problem.elements.accumulator);

            let (partial_indices_prep, partial_indices_arg) =
                if problem.operation.carrier().carries_indices() {
                    let handle = TensorHandle::new(
                        workspace.partial_indices,
                        partial_shape,
                        partial_strides,
                        counter,
                    );
                    let bound = ReduceBinder::bind_at(
                        &launcher,
                        problem,
                        handle.binding(),
                        PARTIALS,
                        counter,
                        lane_count,
                    )?;
                    let (prep, arg) = TileTensorTemplate::from_bound(bound, counter);
                    (Some(prep), Some(arg))
                } else {
                    (None, None)
                };

            let arrivals_arg =
                TensorHandle::new_contiguous([row_boxes], workspace.arrivals, counter)
                    .binding()
                    .into_tensor_arg()
                    .into_buffer_arg();

            let operands = buffer_in.map_or_else(
                || KernelOperandsLaunch::two_u32_scalars(part_count, value_count),
                |input| {
                    KernelOperandsLaunch::one_input_with_two_u32_scalars(
                        input,
                        part_count,
                        value_count,
                    )
                },
            );
            let merge = HypercubeMergeArgs {
                aux_out0: indices,
                aux_out1: partial_indices_arg,
                slots: Some(partials_arg),
                arrivals: Some(arrivals_arg),
                raw_outputs: None,
            };
            let required_partials = ReduceWorkspaceCapacity {
                value_count: partial_value_count,
                index_count: match problem.operation.carrier().carries_indices() {
                    true => partial_value_count,
                    false => 0,
                },
                arrival_count: row_boxes,
                partials_start_bytes: 0,
                partial_indices_start_bytes: 0,
                arrivals_start_bytes: 0,
            };
            let last = LastArrivalPrepared {
                partials: partials_prep,
                partial_indices: partial_indices_prep,
                row_boxes,
                part_count,
                value_count,
                accumulator: problem.elements.accumulator,
                required_partials,
            };
            (operands, merge, Some(last))
        }
        Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
            return Err(Decline::Unserved {
                why: "prepared reduce launch only supports Unit, Plane, Cube, and Hypercube scopes",
            }
            .into());
        }
    };

    let partitioning = launcher.partitioning_arg();
    let compiled = CompiledComposeLaunch::<O, I>::prepare(
        client,
        prepared,
        launcher,
        LaunchOperands {
            partitioning,
            operands,
            elements: compiled_elements,
            output_width_count,
        },
        unbound_in,
        out,
        merge,
    )
    .map_err(map_compile_err)?;

    Ok(PreparedNonAtomicCore {
        compiled,
        last_arrival,
    })
}

pub(crate) fn prepare_stored_non_atomic(
    tensors: &ReduceTensors,
    prepared: &PreparedLaunch,
) -> Result<PreparedReduceLaunch, PrepareLaunchError> {
    let problem = tensors.problem();
    let (launcher, binding) = ReduceBinder::bind(tensors, prepared)?;
    let (in_prep, in_arg) = TileTensorTemplate::from_bound(binding.input, problem.elements.input);
    let (out_prep, out_arg) = TileTensorTemplate::from_bound(binding.out, problem.elements.out);
    let (idx_prep, idx_arg) = match (binding.indices, problem.indices) {
        (Some(idx), Some(stated)) => {
            let (p, a) = TileTensorTemplate::from_bound(idx, stated.element);
            (Some(p), Some(a))
        }
        _ => (None, None),
    };
    let core = prepare_non_atomic_core::<StoredTileOperand, PreparedTileDestination>(
        problem,
        tensors.client(),
        launcher,
        prepared,
        Some(in_arg),
        None,
        out_arg,
        idx_arg,
        binding.workspace,
    )?;
    Ok(PreparedReduceLaunch {
        inner: PreparedReduceInner::NonAtomic(Box::new(PreparedNonAtomicStored {
            core,
            input: in_prep,
            out: out_prep,
            indices: idx_prep,
        })),
    })
}

pub(crate) fn prepare_unbound_to_non_atomic<I: TileOperand, O: DestinationLaunch>(
    tensors: &ReduceTensors<Geometry, Geometry>,
    prepared: &PreparedLaunch,
    input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    output: impl FnOnce(Unbound) -> O::Operand,
) -> Result<PreparedReduceUnboundLaunch<I, O>, PrepareLaunchError> {
    let problem = tensors.problem();
    let (launcher, binding) = ReduceBinder::bind_unbound_io(tensors, prepared)?;
    let input_unbound = binding.input.clone();
    let input_spec = Arc::new(input_unbound.spec.clone());
    let output_unbound = binding.out.clone();
    let output_spec = Arc::new(output_unbound.spec.clone());
    let in_arg = input(binding.input);
    let out_arg = output(binding.out);
    let core = prepare_non_atomic_core::<I, O>(
        problem,
        tensors.client(),
        launcher,
        prepared,
        None,
        Some(in_arg),
        out_arg,
        None,
        binding.workspace,
    )?;
    Ok(PreparedReduceUnboundLaunch {
        core,
        input_unbound,
        input_spec,
        output_unbound,
        output_spec,
    })
}

pub(crate) fn prepare_stored_atomic(
    hw: &Hardware,
    tensors: &ReduceTensors,
    prepared: &PreparedLaunch,
) -> Result<PreparedReduceLaunch, PrepareLaunchError> {
    let problem = tensors.problem();
    let zero_prepared = ReduceCandidate::prepare_zero(hw, problem)?;
    let (zero_launcher, zero_out_bound) = ReduceBinder::bind_out(tensors, &zero_prepared)?;
    let (atomic_launcher, binding) = ReduceBinder::bind(tensors, prepared)?;

    let (zero_out_prep, zero_out_arg) =
        TileTensorTemplate::from_bound(zero_out_bound, problem.elements.out);
    let (in_prep, in_arg) = TileTensorTemplate::from_bound(binding.input, problem.elements.input);
    let (out_prep, _out_arg_unused) =
        TileTensorTemplate::from_bound(binding.out, problem.elements.out);
    let atomic_out_arg = (
        tensors.out().clone().into_tensor_arg(),
        out_prep.vector_size(),
        out_prep.spec().clone(),
    );

    let zero_elements = [problem.elements.out; 4];
    let zero_part = zero_launcher.partitioning_arg();
    let zero = CompiledComposeLaunch::<PreparedTileDestination, StoredTileOperand>::prepare(
        tensors.client(),
        &zero_prepared,
        zero_launcher,
        LaunchOperands {
            partitioning: zero_part,
            operands: KernelOperandsLaunch::empty(),
            elements: zero_elements,
            output_width_count: zero_prepared.width(),
        },
        None,
        zero_out_arg,
        HypercubeMergeArgs::empty(),
    )
    .map_err(map_compile_err)?;

    let atomic_elements = problem.compiled_compose_elements();
    let atomic_part = atomic_launcher.partitioning_arg();
    let atomic = CompiledComposeLaunch::<PreparedAtomicDestination, StoredTileOperand>::prepare(
        tensors.client(),
        prepared,
        atomic_launcher,
        LaunchOperands {
            partitioning: atomic_part,
            operands: KernelOperandsLaunch::one_input(in_arg),
            elements: atomic_elements,
            output_width_count: prepared.width(),
        },
        None,
        atomic_out_arg,
        HypercubeMergeArgs::empty(),
    )
    .map_err(map_compile_err)?;

    Ok(PreparedReduceLaunch {
        inner: PreparedReduceInner::Atomic(Box::new(PreparedAtomicCore {
            zero,
            zero_out: zero_out_prep,
            atomic,
            input: in_prep,
            out: out_prep,
        })),
    })
}
