//! Reusable prepared launchers for generic CubeK reductions ([`PreparedReduceLaunch`]
//! and [`PreparedReduceUnboundLaunch`]).
//!
//! Preparation runs structural preparation (`cubek-compose` [`PreparedLaunch`]), tile
//! derivation, and [`Client::prepare_kernel`] once; subsequent launches rebind only runtime
//! buffer handles (and workspace handles for last-arrival hypercube reductions) without
//! repeating structural preparation, tile derivation, `KernelId` hashing, or server module
//! lookup.

use crate::PrepareLaunchError;
use crate::kernels::{
    PARTIALS, ReduceBinder, ReduceCandidate, ReduceRoutineProblem, ReduceTensors, ReduceWorkspace,
    ReduceWorkspaceCapacity, WORKSPACE_CHECKED_BY_PREPARE,
};
use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::server::{Handle, PreparedKernel};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{
    AccumulateArgLaunch, Bound, Decline, Destination, DestinationLaunch, StoredTileOperand,
    TileOperand, Unbound,
};
use cubecl::tile::{Geometry, Launcher, Partitioning, Tile, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::zspace::{Shape, Strides};
use cubek_compose::{
    AtomicDestination, KernelOperandsLaunch, PreparedLaunch, cube_composition_kernel,
    hypercube_composition_kernel, plane_composition_kernel, unit_composition_kernel,
};
use cubek_std::Hardware;
use cubek_std::routine::Breakable;
use cubek_std::scope::Scope;
use std::sync::Arc;

/// Stored-buffer [`Destination`] taking a pre-rebound [`TileTensorLaunch`] directly without
/// needing a [`Bound`] wrapper at warm launch time.
struct PreparedTileDestination;

#[cube]
impl Destination for PreparedTileDestination {
    type Arg<E: Numeric> = TileTensor<'static>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        arg.tile_mut(partitioning)
    }
}

impl DestinationLaunch for PreparedTileDestination {
    type Operand = TileTensorLaunch;

    fn arg<E: Numeric>(operand: TileTensorLaunch) -> TileTensorLaunch {
        operand
    }
}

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

    /// Rebinds `handle` into an atomic [`AccumulateArgLaunch`] for the atomic
    /// hypercube composition kernel, after verifying `handle` covers the prepared
    /// byte span and slice offset alignment.
    fn rebind_atomic(
        &self,
        handle: Handle,
    ) -> Result<AccumulateArgLaunch<'static, hypercube_composition_kernel::E>, Decline> {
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

/// Pre-derived workspace tile descriptors for last-arrival hypercube reductions.
#[derive(Clone, Debug)]
struct LastArrivalPrepared {
    partials: PreparedTileTensor,
    partial_indices: Option<PreparedTileTensor>,
    row_boxes: usize,
    part_count: u32,
    value_count: u32,
    accumulator: ElemType,
    required_partials: ReduceWorkspaceCapacity,
}

/// Shared non-atomic prepared kernel state (used by both [`PreparedReduceLaunch`]
/// and [`PreparedReduceUnboundLaunch`]).
#[derive(Clone)]
struct PreparedNonAtomicCore {
    scope: Scope,
    kernel: PreparedKernel,
    cube_count: CubeCount,
    output_width_count: usize,
    compiled_elements: [ElemType; 4],
    launcher: Launcher,
    last_arrival: Option<LastArrivalPrepared>,
}

impl core::fmt::Debug for PreparedNonAtomicCore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedNonAtomicCore")
            .field("scope", &self.scope)
            .field("kernel", &self.kernel)
            .field("cube_count", &self.cube_count)
            .field("output_width_count", &self.output_width_count)
            .finish()
    }
}

impl PreparedNonAtomicCore {
    /// # Safety
    ///
    /// `buffer_in`, `unbound_in`, and `out` must uphold the prepared kernel's
    /// `CompilationArg` ABI (identical buffer/scalar sequence lengths, element
    /// types, aliasing, `ComptimeOption` presence, and `#[cube(comptime)]`
    /// specifications) and reference valid, aligned buffers covering the prepared
    /// geometry.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_with_args<I: TileOperand, O: DestinationLaunch>(
        &self,
        client: &Client,
        buffer_in: Option<TileTensorLaunch>,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        indices: Option<TileTensorLaunch>,
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), Decline> {
        let partitioning = self.launcher.partitioning_arg();
        let aux_out = ComptimeOptionArgs::from(indices.map(Box::new));
        // SAFETY: preparation validated blueprint, tile boundaries, and shared
        // memory; caller upholds the prepared ABI and buffer validity contract
        // for inputs and `out`, while workspace handles are checked below.
        unsafe {
            match self.scope {
                Scope::Unit => {
                    let operands = buffer_in
                        .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
                    unit_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<unit_composition_kernel::E>(out),
                        aux_out,
                        ComptimeOptionArgs::None,
                        partitioning,
                        self.compiled_elements,
                    );
                }
                Scope::Plane => {
                    let operands = buffer_in
                        .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
                    plane_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<plane_composition_kernel::E>(out),
                        aux_out,
                        ComptimeOptionArgs::None,
                        partitioning,
                        self.compiled_elements,
                    );
                }
                Scope::Cube => {
                    let operands = buffer_in
                        .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
                    cube_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<cube_composition_kernel::E>(out),
                        aux_out,
                        ComptimeOptionArgs::None,
                        partitioning,
                        self.compiled_elements,
                    );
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
                    let partials = last.partials.rebind(ws.partials.clone())?;
                    let partial_indices = last
                        .partial_indices
                        .as_ref()
                        .map(|t| t.rebind(ws.partial_indices.clone()))
                        .transpose()?;
                    let arrivals = BufferArg::from_raw_parts(ws.arrivals.clone(), last.row_boxes);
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
                    hypercube_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        self.cube_count.clone(),
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<hypercube_composition_kernel::E>(out),
                        aux_out,
                        ComptimeOptionArgs::from(partial_indices.map(Box::new)),
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::Some(partials),
                        ComptimeOptionArgs::Some(arrivals),
                        partitioning,
                        self.compiled_elements,
                    );
                }
                Scope::UnitGroup(_) | Scope::PlaneGroup(_) | Scope::CubeGroup(_) => {
                    return Err(Decline::Unserved {
                        why: "prepared reduce launch only supports Unit, Plane, Cube, and Hypercube scopes",
                    });
                }
            }
        }
        Ok(())
    }
}

/// Prepared state for the two-kernel atomic hypercube reduction (zeroing +
/// atomic accumulation).
#[derive(Clone)]
struct PreparedAtomicCore {
    zero_kernel: PreparedKernel,
    zero_cube_count: CubeCount,
    zero_output_width: usize,
    zero_launcher: Launcher,
    zero_out: PreparedTileTensor,
    zero_elements: [ElemType; 4],
    atomic_kernel: PreparedKernel,
    atomic_cube_count: CubeCount,
    atomic_output_width: usize,
    atomic_launcher: Launcher,
    input: PreparedTileTensor,
    out: PreparedTileTensor,
    atomic_elements: [ElemType; 4],
}

impl core::fmt::Debug for PreparedAtomicCore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedAtomicCore")
            .field("zero_kernel", &self.zero_kernel)
            .field("atomic_kernel", &self.atomic_kernel)
            .field("atomic_output_width", &self.atomic_output_width)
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
            PreparedReduceInner::NonAtomic(stored) if stored.core.scope == Scope::Hypercube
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
                };
                // SAFETY: `in_spec`, `out_spec`, and `idx_spec` rebind fresh
                // `Handle`s using the exact frozen shapes, strides, elements,
                // vector widths, and `TileSpec`s that `core.kernel` was prepared
                // with, after verifying byte spans and sub-slice alignment.
                unsafe {
                    core.launch_with_args::<StoredTileOperand, PreparedTileDestination>(
                        client,
                        Some(in_arg),
                        None,
                        out_arg,
                        idx_arg,
                        workspace,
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
                    unit_composition_kernel::launch_prepared_unchecked::<
                        PreparedTileDestination,
                        StoredTileOperand,
                    >(
                        client,
                        &atomic.zero_kernel,
                        atomic.zero_cube_count.clone(),
                        atomic.zero_output_width,
                        KernelOperandsLaunch::empty(),
                        ComptimeOptionArgs::None,
                        zero_out,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        atomic.zero_launcher.partitioning_arg(),
                        atomic.zero_elements,
                    );
                    hypercube_composition_kernel::launch_prepared_unchecked::<
                        AtomicDestination,
                        StoredTileOperand,
                    >(
                        client,
                        &atomic.atomic_kernel,
                        atomic.atomic_cube_count.clone(),
                        atomic.atomic_output_width,
                        KernelOperandsLaunch::one_input(in_arg),
                        ComptimeOptionArgs::None,
                        out_arg,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        atomic.atomic_launcher.partitioning_arg(),
                        atomic.atomic_elements,
                    );
                }
                Ok(())
            }
        }
    }
}

/// Reusable prepared launch for a fused (unbound input + unbound output)
/// [`ReduceCandidate`] over `I: TileOperand` and `O: DestinationLaunch`.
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
        self.core.scope == Scope::Hypercube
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
            self.core
                .launch_with_args::<I, O>(client, None, Some(input), output, None, workspace)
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
fn prepare_last_arrival_kernel<I: TileOperand, O: DestinationLaunch>(
    problem: &ReduceRoutineProblem,
    client: &Client,
    launcher: &Launcher,
    prepared: &PreparedLaunch,
    buffer_in: Option<TileTensorLaunch>,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: O::Operand,
    indices: Option<TileTensorLaunch>,
    workspace: Option<ReduceWorkspace>,
) -> Result<(PreparedKernel, LastArrivalPrepared), PrepareLaunchError> {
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
    let lane_count = prepared.width();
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
        launcher,
        problem,
        partials_handle.binding(),
        PARTIALS,
        problem.elements.accumulator,
        lane_count,
    )?;
    let (partials_prep, partials_arg) =
        PreparedTileTensor::from_bound(partials_bound, problem.elements.accumulator);

    let (partial_indices_prep, partial_indices_arg) =
        if problem.operation.carrier().carries_indices() {
            let handle = TensorHandle::new(
                workspace.partial_indices,
                partial_shape,
                partial_strides,
                counter,
            );
            let bound = ReduceBinder::bind_at(
                launcher,
                problem,
                handle.binding(),
                PARTIALS,
                counter,
                lane_count,
            )?;
            let (prep, arg) = PreparedTileTensor::from_bound(bound, counter);
            (Some(prep), Some(arg))
        } else {
            (None, None)
        };

    let arrivals_arg = TensorHandle::new_contiguous([row_boxes], workspace.arrivals, counter)
        .binding()
        .into_tensor_arg()
        .into_buffer_arg();

    let operands = buffer_in.map_or_else(
        || KernelOperandsLaunch::two_u32_scalars(part_count, value_count),
        |input| KernelOperandsLaunch::one_input_with_two_u32_scalars(input, part_count, value_count),
    );
    let kernel = hypercube_composition_kernel::prepare_unchecked::<O, I>(
        client,
        prepared.grid().launch.cube_dim,
        lane_count,
        operands,
        ComptimeOptionArgs::from(unbound_in),
        O::arg::<hypercube_composition_kernel::E>(out),
        ComptimeOptionArgs::from(indices.map(Box::new)),
        ComptimeOptionArgs::from(partial_indices_arg.map(Box::new)),
        ComptimeOptionArgs::None,
        ComptimeOptionArgs::Some(partials_arg),
        ComptimeOptionArgs::Some(arrivals_arg),
        launcher.partitioning_arg(),
        prepared.blueprint().clone(),
        problem.compiled_compose_elements(),
    )?;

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
            part_count,
            value_count,
            accumulator: problem.elements.accumulator,
            required_partials,
        },
    ))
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
) -> Result<PreparedNonAtomicCore, PrepareLaunchError> {
    let scope = prepared.blueprint().scope();
    let output_width_count = prepared.width();
    let compiled_elements = problem.compiled_compose_elements();
    let cube_dim = prepared.grid().launch.cube_dim;
    let blueprint = prepared.blueprint().clone();

    let (kernel, last_arrival) = match scope {
        Scope::Unit => {
            let operands = buffer_in
                .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
            let address_type = AddressType::U32.max(operands.required_address_type());
            let k = unit_composition_kernel::prepare_unchecked::<O, I>(
                client,
                cube_dim,
                address_type,
                output_width_count,
                operands,
                ComptimeOptionArgs::from(unbound_in),
                O::arg::<unit_composition_kernel::E>(out),
                ComptimeOptionArgs::from(indices.map(Box::new)),
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                blueprint,
                compiled_elements,
            )?;
            (k, None)
        }
        Scope::Plane => {
            let operands = buffer_in
                .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
            let k = plane_composition_kernel::prepare_unchecked::<O, I>(
                client,
                cube_dim,
                output_width_count,
                operands,
                ComptimeOptionArgs::from(unbound_in),
                O::arg::<plane_composition_kernel::E>(out),
                ComptimeOptionArgs::from(indices.map(Box::new)),
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                blueprint,
                compiled_elements,
            )?;
            (k, None)
        }
        Scope::Cube => {
            let operands = buffer_in
                .map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
            let k = cube_composition_kernel::prepare_unchecked::<O, I>(
                client,
                cube_dim,
                output_width_count,
                operands,
                ComptimeOptionArgs::from(unbound_in),
                O::arg::<cube_composition_kernel::E>(out),
                ComptimeOptionArgs::from(indices.map(Box::new)),
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                blueprint,
                compiled_elements,
            )?;
            (k, None)
        }
        Scope::Hypercube => {
            let (k, last) = prepare_last_arrival_kernel::<I, O>(
                problem, client, &launcher, prepared, buffer_in, unbound_in, out, indices,
                workspace,
            )?;
            (k, Some(last))
        }
        Scope::UnitGroup(_) | Scope::PlaneGroup(_) | Scope::CubeGroup(_) => {
            return Err(Decline::Unserved {
                why: "prepared reduce launch only supports Unit, Plane, Cube, and Hypercube scopes",
            }
            .into());
        }
    };

    Ok(PreparedNonAtomicCore {
        scope,
        kernel,
        cube_count: prepared.grid().launch.cube_count.clone(),
        output_width_count,
        compiled_elements,
        launcher,
        last_arrival,
    })
}

pub(crate) fn prepare_stored_non_atomic(
    tensors: &ReduceTensors,
    prepared: &PreparedLaunch,
) -> Result<PreparedReduceLaunch, PrepareLaunchError> {
    let problem = tensors.problem();
    let (launcher, binding) = ReduceBinder::bind(tensors, prepared)?;
    let (in_prep, in_arg) = PreparedTileTensor::from_bound(binding.input, problem.elements.input);
    let (out_prep, out_arg) = PreparedTileTensor::from_bound(binding.out, problem.elements.out);
    let (idx_prep, idx_arg) = match (binding.indices, problem.indices) {
        (Some(idx), Some(stated)) => {
            let (p, a) = PreparedTileTensor::from_bound(idx, stated.element);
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
        _phantom: core::marker::PhantomData,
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

    let zero_elements = [problem.elements.out; 4];
    let zero_kernel =
        unit_composition_kernel::prepare_unchecked::<PreparedTileDestination, StoredTileOperand>(
            tensors.client(),
            zero_prepared.grid().launch.cube_dim,
            AddressType::U32,
            zero_prepared.width(),
            KernelOperandsLaunch::empty(),
            ComptimeOptionArgs::None,
            zero_out_arg,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            zero_launcher.partitioning_arg(),
            zero_prepared.blueprint().clone(),
            zero_elements,
        )?;

    let atomic_elements = problem.compiled_compose_elements();
    let atomic_kernel =
        hypercube_composition_kernel::prepare_unchecked::<AtomicDestination, StoredTileOperand>(
            tensors.client(),
            prepared.grid().launch.cube_dim,
            prepared.width(),
            KernelOperandsLaunch::one_input(in_arg),
            ComptimeOptionArgs::None,
            atomic_out_arg,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            atomic_launcher.partitioning_arg(),
            prepared.blueprint().clone(),
            atomic_elements,
        )?;

    Ok(PreparedReduceLaunch {
        inner: PreparedReduceInner::Atomic(Box::new(PreparedAtomicCore {
            zero_kernel,
            zero_cube_count: zero_prepared.grid().launch.cube_count.clone(),
            zero_output_width: zero_prepared.width(),
            zero_launcher,
            zero_out: zero_out_prep,
            zero_elements,
            atomic_kernel,
            atomic_cube_count: prepared.grid().launch.cube_count.clone(),
            atomic_output_width: prepared.width(),
            atomic_launcher,
            input: in_prep,
            out: out_prep,
            atomic_elements,
        })),
    })
}
