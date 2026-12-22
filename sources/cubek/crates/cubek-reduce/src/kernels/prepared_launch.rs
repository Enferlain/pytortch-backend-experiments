//! Reusable prepared launchers for generic CubeK reductions ([`PreparedReduceLaunch`]
//! and [`PreparedReduceUnboundLaunch`]).
//!
//! Preparation runs routine selection/preparation, tile derivation, and
//! [`Client::prepare_kernel`] once; subsequent launches rebind only runtime buffer
//! handles (and workspace handles for last-arrival hypercube reductions) without
//! repeating `Routine::prepare`, tile derivation, `KernelId` hashing, or server
//! module lookup.

use crate::PrepareLaunchError;
use crate::kernels::routines::{ReduceSplitExtents, ReduceSplitExtentsLaunch};
use crate::kernels::{
    CubeStagedReduceBlueprint, HypercubeAtomicReduceBlueprint, HypercubeAtomicReduceRoutine,
    HypercubeLastArrivalReduceBlueprint, PARTIALS, PlaneShuffleReduceBlueprint, ReduceBinder,
    ReduceBlueprint, ReduceRoutineProblem, ReduceTensors, ReduceWorkspace, ReduceWorkspaceCapacity,
    StoredTileDestination, UnitDirectReduceBlueprint, UnitDirectZeroReduceRoutine,
    WORKSPACE_CHECKED_BY_PREPARE, cube_staged_reduce_kernel, hypercube_atomic_reduce_kernel,
    hypercube_last_arrival_reduce_kernel, plane_shuffle_reduce_kernel, unit_direct_reduce_kernel,
    unit_direct_zero_reduce_kernel,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::server::{Handle, PreparedKernel};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{
    AccumulateArgLaunch, Bound, Decline, DestinationLaunch, StoredTileOperand, TileOperand, Unbound,
};
use cubecl::tile::{Geometry, Launcher, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::zspace::{Shape, Strides};
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_std::Hardware;
use cubek_std::routine::{Breakable, Grid, Routine};
use std::sync::Arc;

type IndicesArg = ComptimeOptionArgs<&'static mut TileTensor<'static>>;

/// Minimum byte span required to safely address every element of a tensor with
/// `shape`, `strides`, and `elem_size` bytes per element.
fn required_tensor_bytes(shape: &[usize], strides: &[usize], elem_size: usize) -> u64 {
    if shape.is_empty() || shape.contains(&0) {
        return 0;
    }
    let max_offset = shape
        .iter()
        .zip(strides.iter())
        .fold(0u64, |acc, (&dim, &stride)| {
            let span = (dim as u64 - 1).saturating_mul(stride as u64);
            acc.saturating_add(span)
        });
    max_offset
        .saturating_add(1)
        .saturating_mul(elem_size as u64)
}

/// Pre-derived tile-tensor binding metadata for O(1) runtime `Handle` rebinding
/// without re-running `Launcher::arg` or tile layout derivation.
#[derive(Clone, Debug)]
struct PreparedTileTensor {
    shape: Shape,
    strides: Strides,
    element: ElemType,
    bound_width: usize,
    vector_size: usize,
    required_bytes: u64,
    spec: Arc<TileSpec>,
}

impl PreparedTileTensor {
    /// Extracts reusable labelled shape, strides, width, byte-span requirement,
    /// and shared `TileSpec` from `bound`, returning `(reusable, initial_launch)`.
    fn from_bound(bound: Bound, element: ElemType) -> (Self, TileTensorLaunch) {
        let spec = Arc::new(bound.spec().clone());
        let bound_width = bound.bound_width();
        let vector_size = bound.vector_size();
        let tensor = bound.tensor();
        let (shape, strides) = match &tensor {
            TensorArg::Handle { handle, .. } => (handle.shape.clone(), handle.strides.clone()),
            TensorArg::Alias { .. } => {
                unreachable!("reduce bindings are concrete tensor handles, not aliases")
            }
        };
        let required_bytes = required_tensor_bytes(&shape, &strides, element.size());
        let launch = TileTensorLaunch::new_shared(tensor, element, bound_width, Arc::clone(&spec));
        let prepared = Self {
            shape,
            strides,
            element,
            bound_width,
            vector_size,
            required_bytes,
            spec,
        };
        (prepared, launch)
    }

    /// Rebinds `handle` into a fresh [`TileTensorLaunch`] sharing the pre-derived
    /// `Arc<TileSpec>`, after verifying `handle` covers the prepared byte span and
    /// slice offset alignment.
    fn rebind(&self, handle: Handle) -> Result<TileTensorLaunch, Decline> {
        if handle.size_in_used() < self.required_bytes {
            return Err(Decline::Unserved {
                why: "buffer handle is smaller than the prepared reduce tensor byte span",
            });
        }
        let align_bytes = (self.bound_width.max(1) * self.element.size()) as u64;
        if align_bytes > 1 && !handle.offset_start.unwrap_or(0).is_multiple_of(align_bytes) {
            return Err(Decline::Unserved {
                why: "buffer handle offset is misaligned for the prepared vector width",
            });
        }
        // SAFETY: verified above that `handle` covers `self.required_bytes` and
        // its sub-slice offset satisfies the prepared vector alignment for
        // `(self.shape, self.strides, self.element)`.
        let binding = unsafe {
            TensorBinding::from_raw_parts(handle, self.strides.clone(), self.shape.clone())
        };
        Ok(TileTensorLaunch::new_shared(
            binding.into_tensor_arg(),
            self.element,
            self.bound_width,
            Arc::clone(&self.spec),
        ))
    }

    /// Rebinds `handle` into an atomic [`AccumulateArgLaunch`] for
    /// `HypercubeAtomicReduceRoutine`, after verifying `handle` covers the prepared
    /// byte span and slice offset alignment.
    fn rebind_atomic(
        &self,
        handle: Handle,
    ) -> Result<AccumulateArgLaunch<'static, hypercube_atomic_reduce_kernel::Out>, Decline> {
        if handle.size_in_used() < self.required_bytes {
            return Err(Decline::Unserved {
                why: "buffer handle is smaller than the prepared reduce tensor byte span",
            });
        }
        let align_bytes = (self.vector_size.max(1) * self.element.size()) as u64;
        if align_bytes > 1 && !handle.offset_start.unwrap_or(0).is_multiple_of(align_bytes) {
            return Err(Decline::Unserved {
                why: "buffer handle offset is misaligned for the prepared vector width",
            });
        }
        // SAFETY: verified above that `handle` covers `self.required_bytes` and
        // its sub-slice offset satisfies the prepared vector alignment for
        // `(self.shape, self.strides, self.element)`.
        let binding = unsafe {
            TensorBinding::from_raw_parts(handle, self.strides.clone(), self.shape.clone())
        };
        Ok(AccumulateArgLaunch::new(
            binding.into_tensor_arg(),
            self.vector_size,
            (*self.spec).clone(),
        ))
    }
}

/// Which non-atomic reduce kernel a prepared launch dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonAtomicRoutineKind {
    UnitDirect,
    PlaneShuffle,
    CubeStaged,
    HypercubeLastArrival,
}

/// Carrier family tag so prepared launches dispatch the exact monomorphized
/// kernel without carrying the full `ReduceOperation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CarrierKind {
    Values,
    Indexed,
    TopK,
    TopValues,
}

impl From<ReduceCarrier> for CarrierKind {
    fn from(carrier: ReduceCarrier) -> Self {
        match carrier {
            ReduceCarrier::Values => Self::Values,
            ReduceCarrier::Indexed => Self::Indexed,
            ReduceCarrier::TopK { .. } => Self::TopK,
            ReduceCarrier::TopValues { .. } => Self::TopValues,
        }
    }
}

/// Pre-derived workspace tile descriptors for `HypercubeLastArrivalReduceRoutine`.
#[derive(Clone, Debug)]
struct LastArrivalPrepared {
    partials: PreparedTileTensor,
    partial_indices: Option<PreparedTileTensor>,
    row_boxes: usize,
    extents: ReduceSplitExtents,
    accumulator: ElemType,
    required_partials: ReduceWorkspaceCapacity,
}

/// Shared non-atomic prepared kernel state (used by both [`PreparedReduceLaunch`]
/// and [`PreparedReduceUnboundLaunch`]).
#[derive(Clone)]
struct PreparedNonAtomicCore {
    routine: NonAtomicRoutineKind,
    carrier: CarrierKind,
    kernel: PreparedKernel,
    cube_count: CubeCount,
    lane_count: usize,
    written_per_row: usize,
    box_row_count: usize,
    compiled_elements: [ElemType; 4],
    launcher: Launcher,
    last_arrival: Option<LastArrivalPrepared>,
}

impl core::fmt::Debug for PreparedNonAtomicCore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedNonAtomicCore")
            .field("routine", &self.routine)
            .field("carrier", &self.carrier)
            .field("kernel", &self.kernel)
            .field("cube_count", &self.cube_count)
            .field("lane_count", &self.lane_count)
            .finish()
    }
}

impl PreparedNonAtomicCore {
    /// # Safety
    ///
    /// `input` and `out` must uphold the prepared kernel's `CompilationArg` ABI
    /// (identical buffer/scalar sequence lengths, element types, aliasing,
    /// `ComptimeOption` presence, and `#[cube(comptime)]` specifications) and
    /// reference valid, aligned buffers covering the prepared geometry.
    unsafe fn launch_with_args<I: TileOperand, O: DestinationLaunch>(
        &self,
        client: &Client,
        input: <I::Arg as LaunchArg>::RuntimeArg,
        out: O::Operand,
        indices: IndicesArg,
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), Decline> {
        // SAFETY: caller upholds the prepared ABI contract for `input` and `out`.
        unsafe {
            match self.carrier {
                CarrierKind::Values => self.dispatch_carrier::<ValuesReduceCarrierFamily, I, O>(
                    client, input, out, indices, workspace,
                ),
                CarrierKind::Indexed => self.dispatch_carrier::<IndexedReduceCarrierFamily, I, O>(
                    client, input, out, indices, workspace,
                ),
                CarrierKind::TopK => self.dispatch_carrier::<TopKReduceCarrierFamily, I, O>(
                    client, input, out, indices, workspace,
                ),
                CarrierKind::TopValues => self
                    .dispatch_carrier::<TopValuesReduceCarrierFamily, I, O>(
                        client, input, out, indices, workspace,
                    ),
            }
        }
    }

    unsafe fn dispatch_carrier<F: ReduceCarrierFamily, I: TileOperand, O: DestinationLaunch>(
        &self,
        client: &Client,
        input: <I::Arg as LaunchArg>::RuntimeArg,
        out: O::Operand,
        indices: IndicesArg,
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), Decline> {
        let partitioning = self.launcher.partitioning_arg();
        // SAFETY: preparation validated blueprint, tile boundaries, and shared
        // memory; caller upholds the prepared ABI and buffer validity contract
        // for `input` and `out`, while workspace handles are checked below.
        unsafe {
            match self.routine {
                NonAtomicRoutineKind::UnitDirect => {
                    unit_direct_reduce_kernel::launch_prepared_unchecked::<F, I, O>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.lane_count,
                        self.written_per_row,
                        self.box_row_count,
                        input,
                        O::arg::<unit_direct_reduce_kernel::Out>(out),
                        indices,
                        partitioning,
                        self.compiled_elements,
                    );
                }
                NonAtomicRoutineKind::PlaneShuffle => {
                    plane_shuffle_reduce_kernel::launch_prepared_unchecked::<F, I, O>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.lane_count,
                        self.written_per_row,
                        self.box_row_count,
                        input,
                        O::arg::<plane_shuffle_reduce_kernel::Out>(out),
                        indices,
                        partitioning,
                        self.compiled_elements,
                    );
                }
                NonAtomicRoutineKind::CubeStaged => {
                    cube_staged_reduce_kernel::launch_prepared_unchecked::<F, I, O>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.lane_count,
                        self.written_per_row,
                        self.box_row_count,
                        input,
                        O::arg::<cube_staged_reduce_kernel::Out>(out),
                        indices,
                        partitioning,
                        self.compiled_elements,
                    );
                }
                NonAtomicRoutineKind::HypercubeLastArrival => {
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
                    let partials = last.partials.rebind(ws.partials.clone())?;
                    let partial_indices = last
                        .partial_indices
                        .as_ref()
                        .map(|t| t.rebind(ws.partial_indices.clone()))
                        .transpose()?
                        .into();
                    let arrivals = BufferArg::from_raw_parts(ws.arrivals.clone(), last.row_boxes);
                    let extents = ReduceSplitExtentsLaunch::new(
                        last.extents.part_count,
                        last.extents.value_count,
                    );
                    hypercube_last_arrival_reduce_kernel::launch_prepared_unchecked::<F, I, O>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.lane_count,
                        self.written_per_row,
                        self.box_row_count,
                        input,
                        O::arg::<hypercube_last_arrival_reduce_kernel::Out>(out),
                        indices,
                        partials,
                        partial_indices,
                        arrivals,
                        extents,
                        partitioning,
                        self.compiled_elements,
                    );
                }
            }
        }
        Ok(())
    }
}

/// Prepared state for the two-kernel `HypercubeAtomicReduceRoutine` (zeroing +
/// atomic accumulation).
#[derive(Clone)]
struct PreparedAtomicCore {
    zero_kernel: PreparedKernel,
    zero_cube_count: CubeCount,
    zero_launcher: Launcher,
    zero_out: PreparedTileTensor,
    zero_out_element: ElemType,
    atomic_kernel: PreparedKernel,
    atomic_cube_count: CubeCount,
    atomic_launcher: Launcher,
    lane_count: usize,
    input: PreparedTileTensor,
    out: PreparedTileTensor,
    elements: [ElemType; 3],
}

impl core::fmt::Debug for PreparedAtomicCore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedAtomicCore")
            .field("zero_kernel", &self.zero_kernel)
            .field("atomic_kernel", &self.atomic_kernel)
            .field("lane_count", &self.lane_count)
            .finish()
    }
}

#[derive(Clone, Debug)]
struct PreparedNonAtomicStored {
    core: PreparedNonAtomicCore,
    input: PreparedTileTensor,
    out: PreparedTileTensor,
    indices: Option<PreparedTileTensor>,
}

#[derive(Clone, Debug)]
enum PreparedReduceInner {
    NonAtomic(Box<PreparedNonAtomicStored>),
    Atomic(Box<PreparedAtomicCore>),
}

/// Reusable prepared launch for a stored-buffer [`ReduceCandidate`](crate::kernels::ReduceCandidate)
/// across all five reduce routines (unit, plane, cube, last-arrival hypercube, and
/// zeroed atomic hypercube).
#[derive(Clone, Debug)]
pub struct PreparedReduceLaunch {
    inner: PreparedReduceInner,
}

impl PreparedReduceLaunch {
    /// Whether launching this prepared reduction requires a [`ReduceWorkspace`].
    pub fn requires_workspace(&self) -> bool {
        matches!(
            &self.inner,
            PreparedReduceInner::NonAtomic(stored)
                if stored.core.routine == NonAtomicRoutineKind::HypercubeLastArrival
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
            PreparedReduceInner::NonAtomic(stored) => &stored.core.kernel,
            PreparedReduceInner::Atomic(atomic) => &atomic.atomic_kernel,
        }
    }

    /// The zeroing [`PreparedKernel`] when `self.is_atomic()` is true, or `None`.
    pub fn zero_kernel(&self) -> Option<&PreparedKernel> {
        match &self.inner {
            PreparedReduceInner::NonAtomic(_) => None,
            PreparedReduceInner::Atomic(atomic) => Some(&atomic.zero_kernel),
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
                let in_arg = in_spec.rebind(input)?;
                let out_arg = out_spec.rebind(out)?;
                let idx_arg = match (idx_spec, indices) {
                    (Some(spec), Some(handle)) => Some(spec.rebind(handle)?),
                    _ => None,
                }
                .into();
                // SAFETY: `in_spec`, `out_spec`, and `idx_spec` rebind fresh
                // `Handle`s using the exact frozen shapes, strides, elements,
                // vector widths, and `TileSpec`s that `core.kernel` was prepared
                // with, after verifying byte spans and sub-slice alignment.
                unsafe {
                    core.launch_with_args::<StoredTileOperand, StoredTileDestination>(
                        client, in_arg, out_arg, idx_arg, workspace,
                    )
                }
            }
            PreparedReduceInner::Atomic(atomic) => {
                if indices.is_some() {
                    return Err(Decline::Unserved {
                        why: "atomic hypercube reduce does not write indices",
                    });
                }
                let zero_out = atomic.zero_out.rebind(out.clone())?;
                let in_arg = atomic.input.rebind(input)?;
                let out_arg = atomic.out.rebind_atomic(out)?;
                // SAFETY: both kernels were prepared from validated blueprints;
                // zeroing executes on the same stream before atomic accumulation.
                unsafe {
                    unit_direct_zero_reduce_kernel::launch_prepared_unchecked(
                        client,
                        &atomic.zero_kernel,
                        atomic.zero_cube_count.clone(),
                        zero_out,
                        atomic.zero_launcher.partitioning_arg(),
                        atomic.zero_out_element,
                    );
                    hypercube_atomic_reduce_kernel::launch_prepared_unchecked::<StoredTileOperand>(
                        client,
                        &atomic.atomic_kernel,
                        atomic.atomic_cube_count.clone(),
                        atomic.lane_count,
                        in_arg,
                        out_arg,
                        atomic.atomic_launcher.partitioning_arg(),
                        atomic.elements,
                    );
                }
                Ok(())
            }
        }
    }
}

/// Reusable prepared launch for a fused (unbound input + unbound output)
/// [`ReduceCandidate`](crate::kernels::ReduceCandidate) over `I: TileOperand`
/// and `O: DestinationLaunch`.
pub struct PreparedReduceUnboundLaunch<I: TileOperand, O: DestinationLaunch> {
    core: PreparedNonAtomicCore,
    input_unbound: Unbound,
    input_spec: Arc<TileSpec>,
    output_unbound: Unbound,
    output_spec: Arc<TileSpec>,
    _phantom: core::marker::PhantomData<fn() -> (I, O)>,
}

impl<I: TileOperand, O: DestinationLaunch> Clone for PreparedReduceUnboundLaunch<I, O> {
    fn clone(&self) -> Self {
        Self {
            core: self.core.clone(),
            input_unbound: self.input_unbound.clone(),
            input_spec: Arc::clone(&self.input_spec),
            output_unbound: self.output_unbound.clone(),
            output_spec: Arc::clone(&self.output_spec),
            _phantom: core::marker::PhantomData,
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
        self.core.routine == NonAtomicRoutineKind::HypercubeLastArrival
    }

    /// Whether the prepared kernel was compiled with `static_sizes` enabled.
    pub fn is_static_sizes(&self) -> bool {
        self.core.kernel.kernel_id().static_sizes().is_some()
    }

    /// The compiled [`PreparedKernel`].
    pub fn kernel(&self) -> &PreparedKernel {
        &self.core.kernel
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
    ///   arguments passed to `prepare_launch_unbound_to` (identical `TileSpec` /
    ///   `#[cube(comptime)]` specifications, buffer and scalar sequence lengths,
    ///   element types, `ComptimeOption` presence, vectorization widths, and
    ///   `TensorArg::Handle` vs `Alias` kinds), and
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
            self.core.launch_with_args::<I, O>(
                client,
                input,
                output,
                None::<TileTensorLaunch>.into(),
                workspace,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Internal preparation builders (called by ReduceSettingLauncher)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn prepare_unit_direct_carrier<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: &Launcher,
    input: <I::Arg as LaunchArg>::RuntimeArg,
    out: O::Operand,
    indices: IndicesArg,
    blueprint: UnitDirectReduceBlueprint,
    grid: &Grid,
) -> Result<PreparedKernel, PrepareLaunchError> {
    let lane_count = blueprint.lane_count;
    let written = problem.operation.written_per_row();
    let box_rows = problem.box_row_count_at_lane_count(lane_count);
    let elems = problem.compiled_elements();
    let part = launcher.partitioning_arg();
    let mk = blueprint.microkernel;
    let cube_dim = grid.launch.cube_dim;
    let out = O::arg::<unit_direct_reduce_kernel::Out>(out);
    let prepared = match problem.operation.carrier() {
        ReduceCarrier::Values => {
            unit_direct_reduce_kernel::prepare_unchecked::<ValuesReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::Indexed => {
            unit_direct_reduce_kernel::prepare_unchecked::<IndexedReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::TopK { .. } => {
            unit_direct_reduce_kernel::prepare_unchecked::<TopKReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::TopValues { .. } => {
            unit_direct_reduce_kernel::prepare_unchecked::<TopValuesReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
    };
    Ok(prepared)
}

#[allow(clippy::too_many_arguments)]
fn prepare_plane_shuffle_carrier<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: &Launcher,
    input: <I::Arg as LaunchArg>::RuntimeArg,
    out: O::Operand,
    indices: IndicesArg,
    blueprint: PlaneShuffleReduceBlueprint,
    grid: &Grid,
) -> Result<PreparedKernel, PrepareLaunchError> {
    let lane_count = blueprint.lane_count;
    let written = problem.operation.written_per_row();
    let box_rows = problem.box_row_count_at_lane_count(lane_count);
    let elems = problem.compiled_elements();
    let part = launcher.partitioning_arg();
    let mk = blueprint.microkernel;
    let cube_dim = grid.launch.cube_dim;
    let out = O::arg::<plane_shuffle_reduce_kernel::Out>(out);
    let prepared = match problem.operation.carrier() {
        ReduceCarrier::Values => {
            plane_shuffle_reduce_kernel::prepare_unchecked::<ValuesReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::Indexed => {
            plane_shuffle_reduce_kernel::prepare_unchecked::<IndexedReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::TopK { .. } => {
            plane_shuffle_reduce_kernel::prepare_unchecked::<TopKReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::TopValues { .. } => {
            plane_shuffle_reduce_kernel::prepare_unchecked::<TopValuesReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
    };
    Ok(prepared)
}

#[allow(clippy::too_many_arguments)]
fn prepare_cube_staged_carrier<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: &Launcher,
    input: <I::Arg as LaunchArg>::RuntimeArg,
    out: O::Operand,
    indices: IndicesArg,
    blueprint: CubeStagedReduceBlueprint,
    grid: &Grid,
) -> Result<PreparedKernel, PrepareLaunchError> {
    let lane_count = blueprint.lane_count;
    let written = problem.operation.written_per_row();
    let box_rows = problem.box_row_count_at_lane_count(lane_count);
    let elems = problem.compiled_elements();
    let part = launcher.partitioning_arg();
    let mk = blueprint.microkernel;
    let cube_dim = grid.launch.cube_dim;
    let out = O::arg::<cube_staged_reduce_kernel::Out>(out);
    let prepared = match problem.operation.carrier() {
        ReduceCarrier::Values => {
            cube_staged_reduce_kernel::prepare_unchecked::<ValuesReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::Indexed => {
            cube_staged_reduce_kernel::prepare_unchecked::<IndexedReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::TopK { .. } => {
            cube_staged_reduce_kernel::prepare_unchecked::<TopKReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
        ReduceCarrier::TopValues { .. } => {
            cube_staged_reduce_kernel::prepare_unchecked::<TopValuesReduceCarrierFamily, I, O>(
                client, cube_dim, lane_count, written, box_rows, input, out, indices, part, mk,
                elems,
            )?
        }
    };
    Ok(prepared)
}

#[allow(clippy::too_many_arguments)]
fn prepare_last_arrival_carrier<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: &Launcher,
    input: <I::Arg as LaunchArg>::RuntimeArg,
    out: O::Operand,
    indices: IndicesArg,
    workspace: Option<ReduceWorkspace>,
    blueprint: HypercubeLastArrivalReduceBlueprint,
    grid: &Grid,
) -> Result<(PreparedKernel, LastArrivalPrepared), PrepareLaunchError> {
    let extents = ReduceSplitExtents::new(problem, &blueprint.partitioning);
    let Some(workspace) = workspace else {
        let broken: Result<(), Decline> = Breakable::broken(WORKSPACE_CHECKED_BY_PREPARE);
        return Err(broken.unwrap_err().into());
    };
    let partial_count = blueprint.partitioning.space().extent(PARTIALS);
    let partial_shape = problem.shape_with_reduced_count(partial_count);
    let partial_value_count: usize = partial_shape.iter().product();
    let counter = ElemType::UInt(UIntKind::U32);
    let partials_handle = TensorHandle::new_contiguous(
        partial_shape.clone(),
        workspace.partials,
        problem.elements.accumulator,
    );
    let row_boxes = problem.row_box_count_at_lane_count(blueprint.lane_count);
    let arrivals_handle = TensorHandle::new_contiguous([row_boxes], workspace.arrivals, counter);
    let bind_partials = |handle: TensorHandle, element| {
        ReduceBinder::bind_at(
            launcher,
            problem,
            handle.binding(),
            PARTIALS,
            element,
            blueprint.lane_count,
        )
    };
    let partials_bound = bind_partials(partials_handle, problem.elements.accumulator)?;
    let (partials_prep, partials_arg) =
        PreparedTileTensor::from_bound(partials_bound, problem.elements.accumulator);
    let (partial_indices_prep, partial_indices_arg) =
        if problem.operation.carrier().carries_indices() {
            let handle =
                TensorHandle::new_contiguous(partial_shape, workspace.partial_indices, counter);
            let bound = bind_partials(handle, counter)?;
            let (prep, arg) = PreparedTileTensor::from_bound(bound, counter);
            (Some(prep), Some(arg))
        } else {
            (None, None)
        };
    let arrivals_arg = arrivals_handle
        .binding()
        .into_tensor_arg()
        .into_buffer_arg();
    let extents_arg = ReduceSplitExtentsLaunch::new(extents.part_count, extents.value_count);

    let lane_count = blueprint.lane_count;
    let written = problem.operation.written_per_row();
    let box_rows = problem.box_row_count_at_lane_count(lane_count);
    let elems = problem.compiled_elements();
    let part = launcher.partitioning_arg();
    let mk = blueprint.microkernel;
    let cube_dim = grid.launch.cube_dim;
    let out = O::arg::<hypercube_last_arrival_reduce_kernel::Out>(out);
    let partial_indices_opt = partial_indices_arg.into();

    let kernel = match problem.operation.carrier() {
        ReduceCarrier::Values => hypercube_last_arrival_reduce_kernel::prepare_unchecked::<
            ValuesReduceCarrierFamily,
            I,
            O,
        >(
            client,
            cube_dim,
            lane_count,
            written,
            box_rows,
            input,
            out,
            indices,
            partials_arg,
            partial_indices_opt,
            arrivals_arg,
            extents_arg,
            part,
            mk,
            elems,
        )?,
        ReduceCarrier::Indexed => hypercube_last_arrival_reduce_kernel::prepare_unchecked::<
            IndexedReduceCarrierFamily,
            I,
            O,
        >(
            client,
            cube_dim,
            lane_count,
            written,
            box_rows,
            input,
            out,
            indices,
            partials_arg,
            partial_indices_opt,
            arrivals_arg,
            extents_arg,
            part,
            mk,
            elems,
        )?,
        ReduceCarrier::TopK { .. } => {
            hypercube_last_arrival_reduce_kernel::prepare_unchecked::<TopKReduceCarrierFamily, I, O>(
                client,
                cube_dim,
                lane_count,
                written,
                box_rows,
                input,
                out,
                indices,
                partials_arg,
                partial_indices_opt,
                arrivals_arg,
                extents_arg,
                part,
                mk,
                elems,
            )?
        }
        ReduceCarrier::TopValues { .. } => {
            hypercube_last_arrival_reduce_kernel::prepare_unchecked::<
                TopValuesReduceCarrierFamily,
                I,
                O,
            >(
                client,
                cube_dim,
                lane_count,
                written,
                box_rows,
                input,
                out,
                indices,
                partials_arg,
                partial_indices_opt,
                arrivals_arg,
                extents_arg,
                part,
                mk,
                elems,
            )?
        }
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

    Ok((
        kernel,
        LastArrivalPrepared {
            partials: partials_prep,
            partial_indices: partial_indices_prep,
            row_boxes,
            extents,
            accumulator: problem.elements.accumulator,
            required_partials,
        },
    ))
}

pub(crate) enum NonAtomicBlueprint {
    UnitDirect(UnitDirectReduceBlueprint),
    PlaneShuffle(PlaneShuffleReduceBlueprint),
    CubeStaged(CubeStagedReduceBlueprint),
    HypercubeLastArrival(HypercubeLastArrivalReduceBlueprint),
}

#[allow(clippy::too_many_arguments)]
fn prepare_non_atomic_core<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: Launcher,
    input: <I::Arg as LaunchArg>::RuntimeArg,
    out: O::Operand,
    indices: IndicesArg,
    workspace: Option<ReduceWorkspace>,
    blueprint: NonAtomicBlueprint,
    grid: Grid,
) -> Result<PreparedNonAtomicCore, PrepareLaunchError> {
    let (routine, lane_count, kernel, last_arrival) = match blueprint {
        NonAtomicBlueprint::UnitDirect(bp) => {
            let lane_count = bp.lane_count;
            let k = prepare_unit_direct_carrier::<I, O>(
                problem, client, &launcher, input, out, indices, bp, &grid,
            )?;
            (NonAtomicRoutineKind::UnitDirect, lane_count, k, None)
        }
        NonAtomicBlueprint::PlaneShuffle(bp) => {
            let lane_count = bp.lane_count;
            let k = prepare_plane_shuffle_carrier::<I, O>(
                problem, client, &launcher, input, out, indices, bp, &grid,
            )?;
            (NonAtomicRoutineKind::PlaneShuffle, lane_count, k, None)
        }
        NonAtomicBlueprint::CubeStaged(bp) => {
            let lane_count = bp.lane_count;
            let k = prepare_cube_staged_carrier::<I, O>(
                problem, client, &launcher, input, out, indices, bp, &grid,
            )?;
            (NonAtomicRoutineKind::CubeStaged, lane_count, k, None)
        }
        NonAtomicBlueprint::HypercubeLastArrival(bp) => {
            let lane_count = bp.lane_count;
            let (k, last) = prepare_last_arrival_carrier::<I, O>(
                problem, client, &launcher, input, out, indices, workspace, bp, &grid,
            )?;
            (
                NonAtomicRoutineKind::HypercubeLastArrival,
                lane_count,
                k,
                Some(last),
            )
        }
    };

    Ok(PreparedNonAtomicCore {
        routine,
        carrier: problem.operation.carrier().into(),
        kernel,
        cube_count: grid.launch.cube_count,
        lane_count,
        written_per_row: problem.operation.written_per_row(),
        box_row_count: problem.box_row_count_at_lane_count(lane_count),
        compiled_elements: problem.compiled_elements(),
        launcher,
        last_arrival,
    })
}

pub(crate) fn prepare_stored_non_atomic<M>(
    tensors: &ReduceTensors,
    blueprint: ReduceBlueprint<M>,
    grid: Grid,
    wrap: impl FnOnce(ReduceBlueprint<M>) -> NonAtomicBlueprint,
) -> Result<PreparedReduceLaunch, PrepareLaunchError> {
    let problem = tensors.problem();
    let (launcher, binding) = ReduceBinder::bind(tensors, &blueprint, &grid)?;
    let (in_prep, in_arg) = PreparedTileTensor::from_bound(binding.input, problem.elements.input);
    let (out_prep, out_arg) = PreparedTileTensor::from_bound(binding.out, problem.elements.out);
    let (idx_prep, idx_arg) = match (binding.indices, problem.indices) {
        (Some(idx), Some(stated)) => {
            let (p, a) = PreparedTileTensor::from_bound(idx, stated.element);
            (Some(p), Some(a))
        }
        _ => (None, None),
    };
    let core = prepare_non_atomic_core::<StoredTileOperand, StoredTileDestination>(
        problem,
        tensors.client(),
        launcher,
        in_arg,
        out_arg,
        idx_arg.into(),
        binding.workspace,
        wrap(blueprint),
        grid,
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

pub(crate) fn prepare_unbound_to_non_atomic<M, I: TileOperand, O: DestinationLaunch>(
    tensors: &ReduceTensors<Geometry, Geometry>,
    blueprint: ReduceBlueprint<M>,
    grid: Grid,
    input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    output: impl FnOnce(Unbound) -> O::Operand,
    wrap: impl FnOnce(ReduceBlueprint<M>) -> NonAtomicBlueprint,
) -> Result<PreparedReduceUnboundLaunch<I, O>, PrepareLaunchError> {
    let problem = tensors.problem();
    let (launcher, binding) = ReduceBinder::bind_unbound_io(tensors, &blueprint, &grid)?;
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
        in_arg,
        out_arg,
        None::<TileTensorLaunch>.into(),
        binding.workspace,
        wrap(blueprint),
        grid,
    )?;
    Ok(PreparedReduceUnboundLaunch {
        core,
        input_unbound,
        input_spec,
        output_unbound,
        output_spec,
        _phantom: core::marker::PhantomData,
    })
}

pub(crate) fn prepare_stored_atomic(
    hw: &Hardware,
    tensors: &ReduceTensors,
    prepared: (HypercubeAtomicReduceBlueprint, Grid),
) -> Result<PreparedReduceLaunch, PrepareLaunchError> {
    let problem = tensors.problem();
    let (zero_bp, zero_grid) = UnitDirectZeroReduceRoutine::prepare_first_served(hw, problem)?;
    let (blueprint, grid) = prepared;
    let (zero_launcher, zero_out_bound) = ReduceBinder::bind_out(tensors, &zero_bp, &zero_grid)?;
    let (atomic_launcher, binding) = ReduceBinder::bind(tensors, &blueprint, &grid)?;

    let (zero_out_prep, zero_out_arg) =
        PreparedTileTensor::from_bound(zero_out_bound, problem.elements.out);
    let (in_prep, in_arg) = PreparedTileTensor::from_bound(binding.input, problem.elements.input);
    let out_spec = Arc::new(binding.out.spec().clone());
    let out_bound_width = binding.out.bound_width();
    let out_vector_size = binding.out.vector_size();
    let out_tensor = binding.out.tensor();
    let (out_shape, out_strides) = match &out_tensor {
        TensorArg::Handle { handle, .. } => (handle.shape.clone(), handle.strides.clone()),
        TensorArg::Alias { .. } => {
            unreachable!("reduce bindings are concrete tensor handles, not aliases")
        }
    };
    let atomic_out_arg = AccumulateArgLaunch::new(out_tensor, out_vector_size, (*out_spec).clone());
    let required_bytes =
        required_tensor_bytes(&out_shape, &out_strides, problem.elements.out.size());
    let out_prep = PreparedTileTensor {
        shape: out_shape,
        strides: out_strides,
        element: problem.elements.out,
        bound_width: out_bound_width,
        vector_size: out_vector_size,
        required_bytes,
        spec: out_spec,
    };

    let zero_kernel = unit_direct_zero_reduce_kernel::prepare_unchecked(
        tensors.client(),
        zero_grid.launch.cube_dim,
        zero_out_arg,
        zero_launcher.partitioning_arg(),
        zero_bp.microkernel,
        problem.elements.out,
    )?;

    let elements = [
        problem.elements.input,
        problem.elements.accumulator,
        problem.elements.out,
    ];
    let atomic_kernel = hypercube_atomic_reduce_kernel::prepare_unchecked::<StoredTileOperand>(
        tensors.client(),
        grid.launch.cube_dim,
        blueprint.lane_count,
        in_arg,
        atomic_out_arg,
        atomic_launcher.partitioning_arg(),
        blueprint.microkernel,
        elements,
    )?;

    // Keep unused import check satisfied in case routine trait is referenced for docs.
    let _ = HypercubeAtomicReduceRoutine;

    Ok(PreparedReduceLaunch {
        inner: PreparedReduceInner::Atomic(Box::new(PreparedAtomicCore {
            zero_kernel,
            zero_cube_count: zero_grid.launch.cube_count,
            zero_launcher,
            zero_out: zero_out_prep,
            zero_out_element: problem.elements.out,
            atomic_kernel,
            atomic_cube_count: grid.launch.cube_count,
            atomic_launcher,
            lane_count: blueprint.lane_count,
            input: in_prep,
            out: out_prep,
            elements,
        })),
    })
}
