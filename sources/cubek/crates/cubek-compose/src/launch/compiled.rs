//! Shared compiled prepared-kernel launcher ([`CompiledComposeLaunch`]) across all four
//! canonical `cubek-compose` scope kernels (`unit`, `plane`, `cube`, `hypercube`).
//!
//! Structural preparation ([`PreparedLaunch`]) stays client-independent and cacheable. Once a
//! caller binds initial runtime arguments on a [`Client`], [`CompiledComposeLaunch::prepare`] runs
//! `*_composition_kernel::prepare_unchecked` once and caches the resulting [`PreparedKernel`] and
//! tile [`Launcher`]. Subsequent warm launches rebind only runtime handles (typically via
//! [`cubecl::tile::TileTensorTemplate`]) and dispatch directly via `launch_prepared_unchecked`,
//! avoiding per-launch `KernelId` hashing, server module lookup, and redundant split-K counter
//! zeroing kernels when using pre-zeroed self-resetting [`ArrivalCounters::into_arg`].

use core::fmt;
use core::marker::PhantomData;

use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType};
use cubecl::prelude::*;
use cubecl::server::{PreparedKernel, ServerError};
use cubecl::tile::launch::{
    AccumulateArg, AccumulateArgLaunch, Decline, Destination, DestinationLaunch, StoredTileOperand,
    TileOperand,
};
use cubecl::tile::{Launcher, Partitioning, Tile, TileSpec, TileTensor, TileTensorLaunch};
use cubek_std::scope::Scope;

use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::prepared::{HypercubeMergeArgs, LaunchOperands, PreparedLaunch};
use crate::launch::raw_outputs::RawOutputsLaunch;
use crate::prepare::workspace::WorkspaceLayout;
use crate::routines::{
    cube_composition_kernel, hypercube_composition_kernel, plane_composition_kernel,
    unit_composition_kernel,
};

const UNSUPPORTED_COMPILED_SCOPE: &str =
    "compiled compose launch only supports Unit, Plane, Cube, PlaneGroup, and Hypercube scopes";
const OUTPUT_WIDTH_MISMATCH: &str =
    "compiled compose launch output width disagrees with PreparedLaunch::width";
const ZERO_OUTPUT_WIDTH: &str = "compiled compose launch output vector width is at least one";
const EMPTY_COMPOSITION: &str = "compiled compose launch blueprint contains at least one node";

/// Error returned while compiling/preparing a [`CompiledComposeLaunch`].
#[derive(Debug)]
pub enum CompileComposeError {
    /// Structural, binding, or precondition decline.
    Decline(Decline),
    /// Server-side kernel compilation or loading failure.
    Server(ServerError),
}

impl fmt::Display for CompileComposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decline(err) => write!(f, "{err}"),
            Self::Server(err) => write!(f, "{err}"),
        }
    }
}

impl core::error::Error for CompileComposeError {}

impl From<Decline> for CompileComposeError {
    fn from(err: Decline) -> Self {
        Self::Decline(err)
    }
}

impl From<ServerError> for CompileComposeError {
    fn from(err: ServerError) -> Self {
        Self::Server(err)
    }
}

/// Stored-buffer [`Destination`] taking a pre-rebound [`TileTensorLaunch`] directly without
/// needing a [`cubecl::tile::Bound`] wrapper at warm launch time.
pub struct PreparedTileDestination;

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

/// Atomic-accumulation [`Destination`] taking pre-rebound `(TensorArg, vector_size, TileSpec)`
/// directly without needing a [`cubecl::tile::Bound`] wrapper at warm launch time.
pub struct PreparedAtomicDestination;

#[cube]
impl Destination for PreparedAtomicDestination {
    type Arg<E: Numeric> = AccumulateArg<'static, E>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        arg.tile_mut(partitioning)
    }
}

impl DestinationLaunch for PreparedAtomicDestination {
    type Operand = (TensorArg, usize, TileSpec);

    fn arg<E: Numeric>(
        (tensor, lane_count, spec): Self::Operand,
    ) -> AccumulateArgLaunch<'static, E> {
        AccumulateArgLaunch::new(tensor, lane_count, spec)
    }
}

/// Optional auxiliary and hypercube merge arguments passed on each warm launch of a
/// [`CompiledComposeLaunch`].
#[derive(Default)]
pub struct CompiledHypercubeArgs {
    /// Optional primary auxiliary writable output (such as reduction indices).
    pub aux_out0: Option<TileTensorLaunch>,
    /// Optional secondary auxiliary writable output (hypercube only, e.g. partial indices).
    pub aux_out1: Option<TileTensorLaunch>,
    /// Optional writable raw tensor/atomic output bundle.
    pub raw_outputs: Option<RawOutputsLaunch>,
    /// Optional scratch partial-value tensor (last-arrival hypercube launches).
    pub slots: Option<TileTensorLaunch>,
    /// Optional pre-zeroed self-resetting arrival counter buffer (last-arrival hypercube
    /// launches; e.g. from [`cubek_std::tensor::ArrivalCounters::into_arg`]).
    pub arrivals: Option<BufferArg>,
}

impl CompiledHypercubeArgs {
    /// Empty auxiliary/merge bundle for non-hypercube or atomic launches without aux outputs.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Auxiliary bundle carrying only `aux_out0` (for unit/plane/cube/hypercube launches with an
    /// auxiliary output such as argmin/argmax indices).
    pub fn with_aux0(aux_out0: Option<TileTensorLaunch>) -> Self {
        Self {
            aux_out0,
            ..Self::default()
        }
    }

    /// Merge bundle for last-arrival hypercube launches carrying bound scratch `slots` and
    /// pre-zeroed self-resetting `arrivals`.
    pub fn last_arrival(slots: TileTensorLaunch, arrivals: BufferArg) -> Self {
        Self {
            slots: Some(slots),
            arrivals: Some(arrivals),
            ..Self::default()
        }
    }
}

/// Compiled, warm-reusable composition kernel handle across all four canonical `cubek-compose`
/// scopes (`Unit`, `Plane`, `Cube`/`PlaneGroup`, and `Hypercube`).
///
/// Cloning is O(1) (`PreparedKernel` and `Launcher` share internal `Arc`s).
pub struct CompiledComposeLaunch<O: DestinationLaunch, I: TileOperand = StoredTileOperand> {
    scope: Scope,
    kernel: PreparedKernel,
    cube_count: CubeCount,
    output_width_count: usize,
    elements: [ElemType; 4],
    launcher: Launcher,
    workspace_bytes: usize,
    workspace_layout: Option<WorkspaceLayout>,
    supports_sink: bool,
    _phantom: PhantomData<fn() -> (O, I)>,
}

impl<O: DestinationLaunch, I: TileOperand> Clone for CompiledComposeLaunch<O, I> {
    fn clone(&self) -> Self {
        Self {
            scope: self.scope,
            kernel: self.kernel.clone(),
            cube_count: self.cube_count.clone(),
            output_width_count: self.output_width_count,
            elements: self.elements,
            launcher: self.launcher.clone(),
            workspace_bytes: self.workspace_bytes,
            workspace_layout: self.workspace_layout,
            supports_sink: self.supports_sink,
            _phantom: PhantomData,
        }
    }
}

impl<O: DestinationLaunch, I: TileOperand> fmt::Debug for CompiledComposeLaunch<O, I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledComposeLaunch")
            .field("scope", &self.scope)
            .field("kernel", &self.kernel)
            .field("cube_count", &self.cube_count)
            .field("output_width_count", &self.output_width_count)
            .field("elements", &self.elements)
            .field("workspace_bytes", &self.workspace_bytes)
            .field("supports_sink", &self.supports_sink)
            .finish()
    }
}

impl<O: DestinationLaunch, I: TileOperand> CompiledComposeLaunch<O, I> {
    /// Compiles and prepares `prepared` once on `client` for any canonical scope (`Unit`, `Plane`,
    /// `Cube`, `PlaneGroup`, or `Hypercube`), returning a reusable warm launcher.
    ///
    /// For `Scope::Unit`/`Plane`/`Cube`/`PlaneGroup`, `merge.aux_out0` and `merge.raw_outputs`
    /// are forwarded as `aux_out` and `raw_outputs`. For `Scope::Hypercube`, all fields of `merge`
    /// are forwarded to `hypercube_composition_kernel::prepare_unchecked`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        client: &Client,
        prepared: &PreparedLaunch,
        launcher: Launcher,
        operands: LaunchOperands,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        merge: HypercubeMergeArgs,
    ) -> Result<Self, CompileComposeError> {
        if operands.output_width_count == 0 {
            return Err(Decline::Broken {
                condition: ZERO_OUTPUT_WIDTH,
                cause: None,
            }
            .into());
        }
        if prepared.blueprint().step_count() == 0 {
            return Err(Decline::Broken {
                condition: EMPTY_COMPOSITION,
                cause: None,
            }
            .into());
        }

        let scope = prepared.blueprint().scope();
        if scope != Scope::Hypercube
            && (merge.aux_out1.is_some() || merge.slots.is_some() || merge.arrivals.is_some())
        {
            return Err(Decline::Unserved {
                why: "hypercube merge buffers (aux_out1/slots/arrivals) are only valid for Scope::Hypercube",
            }
            .into());
        }
        let cube_dim = prepared.grid().launch.cube_dim;
        let cube_count = prepared.grid().launch.cube_count.clone();
        let blueprint = prepared.blueprint().clone();
        let output_width_count = operands.output_width_count;
        let elements = operands.elements;

        let kernel = match scope {
            Scope::Unit => {
                let max_elem_bytes = elements.iter().map(|e| e.size().max(1)).max().unwrap_or(1);
                let mut address_type = AddressType::from_len(
                    prepared
                        .concrete_space()
                        .cells()
                        .saturating_mul(max_elem_bytes),
                )
                .max(operands.operands.required_address_type())
                .max(
                    merge
                        .raw_outputs
                        .as_ref()
                        .map_or(AddressType::U32, RawOutputsLaunch::required_address_type),
                );
                if let Some(aux) = merge.aux_out0.as_ref() {
                    let aux_bytes =
                        cubecl::tile::launch::TileTensorTemplate::from_launch(aux).required_bytes();
                    if aux_bytes > u32::MAX as u64 {
                        address_type = AddressType::U64;
                    }
                }
                unit_composition_kernel::prepare_unchecked::<O, I>(
                    client,
                    cube_dim,
                    address_type,
                    output_width_count,
                    operands.operands,
                    ComptimeOptionArgs::from(unbound_in),
                    O::arg::<unit_composition_kernel::E>(out),
                    ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                    ComptimeOptionArgs::from(merge.raw_outputs),
                    operands.partitioning,
                    blueprint,
                    elements,
                )?
            }
            Scope::Plane => plane_composition_kernel::prepare_unchecked::<O, I>(
                client,
                cube_dim,
                output_width_count,
                operands.operands,
                ComptimeOptionArgs::from(unbound_in),
                O::arg::<plane_composition_kernel::E>(out),
                ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                ComptimeOptionArgs::from(merge.raw_outputs),
                operands.partitioning,
                blueprint,
                elements,
            )?,
            Scope::Cube | Scope::PlaneGroup(_) => {
                cube_composition_kernel::prepare_unchecked::<O, I>(
                    client,
                    cube_dim,
                    output_width_count,
                    operands.operands,
                    ComptimeOptionArgs::from(unbound_in),
                    O::arg::<cube_composition_kernel::E>(out),
                    ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                    ComptimeOptionArgs::from(merge.raw_outputs),
                    operands.partitioning,
                    blueprint,
                    elements,
                )?
            }
            Scope::Hypercube => {
                if output_width_count != prepared.width() {
                    return Err(Decline::Broken {
                        condition: OUTPUT_WIDTH_MISMATCH,
                        cause: None,
                    }
                    .into());
                }
                hypercube_composition_kernel::prepare_unchecked::<O, I>(
                    client,
                    cube_dim,
                    output_width_count,
                    operands.operands,
                    ComptimeOptionArgs::from(unbound_in),
                    O::arg::<hypercube_composition_kernel::E>(out),
                    ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                    ComptimeOptionArgs::from(merge.aux_out1.map(Box::new)),
                    ComptimeOptionArgs::from(merge.raw_outputs),
                    ComptimeOptionArgs::from(merge.slots),
                    ComptimeOptionArgs::from(merge.arrivals),
                    operands.partitioning,
                    blueprint,
                    elements,
                )?
            }
            Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                return Err(Decline::Broken {
                    condition: UNSUPPORTED_COMPILED_SCOPE,
                    cause: None,
                }
                .into());
            }
        };

        Ok(Self {
            scope,
            kernel,
            cube_count,
            output_width_count,
            elements,
            launcher,
            workspace_bytes: prepared.workspace_bytes(),
            workspace_layout: prepared.workspace_layout(),
            supports_sink: prepared.supports_sink(),
            _phantom: PhantomData,
        })
    }

    /// Returns the execution [`Scope`] of the compiled composition kernel.
    pub fn scope(&self) -> Scope {
        self.scope
    }

    /// Returns the underlying compiled [`PreparedKernel`].
    pub fn kernel(&self) -> &PreparedKernel {
        &self.kernel
    }

    /// Returns whether the compiled kernel baked static sizes (`static_sizes().is_some()`).
    pub fn is_static_sizes(&self) -> bool {
        self.kernel.kernel_id().static_sizes().is_some()
    }

    /// Returns the static/prepared [`CubeCount`].
    pub fn cube_count(&self) -> &CubeCount {
        &self.cube_count
    }

    /// Returns the compiled output vector width in elements.
    pub fn output_width_count(&self) -> usize {
        self.output_width_count
    }

    /// Returns the compiled `[accum, lhs, rhs, out]` element types.
    pub fn elements(&self) -> [ElemType; 4] {
        self.elements
    }

    /// Borrows the cached tile [`Launcher`].
    pub fn launcher(&self) -> &Launcher {
        &self.launcher
    }

    /// Returns the required non-retained workspace bytes reported by preparation.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    /// Returns the structured workspace layout for multi-cube splits, if any.
    pub fn workspace_layout(&self) -> Option<WorkspaceLayout> {
        self.workspace_layout
    }

    /// Returns whether the underlying prepared stage supports external sinks.
    pub fn supports_sink(&self) -> bool {
        self.supports_sink
    }

    /// Dispatches the compiled kernel using its cached [`CubeCount`] and [`Launcher`] partitioning
    /// argument.
    ///
    /// For `Scope::Hypercube` last-arrival splits, `merge.arrivals` is passed directly without
    /// launching a redundant per-call zeroing kernel (callers supply a pre-zeroed self-resetting
    /// arrival counter buffer such as `ArrivalCounters::into_arg()`).
    ///
    /// # Safety
    ///
    /// Every argument in `operands`, `unbound_in`, `out`, and `merge` must match the exact
    /// compilation ABI established at [`prepare`](Self::prepare) time (identical `TileSpec`s,
    /// `ComptimeOption` presence, sequence lengths, element types, vector widths, and alias
    /// topology) and point to valid, properly aligned buffers covering the prepared geometry.
    pub unsafe fn launch(
        &self,
        client: &Client,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        merge: CompiledHypercubeArgs,
    ) -> Result<(), Decline> {
        // SAFETY: forwarded from caller.
        unsafe {
            self.launch_with_partitioning(
                client,
                self.cube_count.clone(),
                self.launcher.partitioning_arg(),
                operands,
                unbound_in,
                out,
                merge,
            )
        }
    }

    /// Like [`launch`](Self::launch), allowing dynamic-shape launches (`!self.is_static_sizes()`)
    /// to supply updated `cube_count` and `partitioning` arguments.
    ///
    /// # Safety
    ///
    /// Same ABI and buffer-validity contract as [`launch`](Self::launch), plus `cube_count` and
    /// `partitioning` must match the runtime tensor extents bound in `operands`/`out`/`merge`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_with_partitioning(
        &self,
        client: &Client,
        cube_count: CubeCount,
        partitioning: PartitioningArg,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        merge: CompiledHypercubeArgs,
    ) -> Result<(), Decline> {
        // SAFETY: caller upholds compiled ABI and buffer-validity invariants.
        unsafe {
            match self.scope {
                Scope::Unit => {
                    unit_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        cube_count,
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<unit_composition_kernel::E>(out),
                        ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                        ComptimeOptionArgs::from(merge.raw_outputs),
                        partitioning,
                        self.elements,
                    );
                }
                Scope::Plane => {
                    plane_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        cube_count,
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<plane_composition_kernel::E>(out),
                        ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                        ComptimeOptionArgs::from(merge.raw_outputs),
                        partitioning,
                        self.elements,
                    );
                }
                Scope::Cube | Scope::PlaneGroup(_) => {
                    cube_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        cube_count,
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<cube_composition_kernel::E>(out),
                        ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                        ComptimeOptionArgs::from(merge.raw_outputs),
                        partitioning,
                        self.elements,
                    );
                }
                Scope::Hypercube => {
                    hypercube_composition_kernel::launch_prepared_unchecked::<O, I>(
                        client,
                        &self.kernel,
                        cube_count,
                        self.output_width_count,
                        operands,
                        ComptimeOptionArgs::from(unbound_in),
                        O::arg::<hypercube_composition_kernel::E>(out),
                        ComptimeOptionArgs::from(merge.aux_out0.map(Box::new)),
                        ComptimeOptionArgs::from(merge.aux_out1.map(Box::new)),
                        ComptimeOptionArgs::from(merge.raw_outputs),
                        ComptimeOptionArgs::from(merge.slots),
                        ComptimeOptionArgs::from(merge.arrivals),
                        partitioning,
                        self.elements,
                    );
                }
                Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                    return Err(Decline::Broken {
                        condition: UNSUPPORTED_COMPILED_SCOPE,
                        cause: None,
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{Composable, CompositionRecorder};
    use crate::settings::{
        CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
        ScopeSettings, UnitCompositionSettings,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::{Dimension, Monoid, TileTensorTemplate};
    use cubek_std::Hardware;
    use cubek_std::algebra::Algebra;
    use cubek_std::operand::OperandBindingSpec;
    use cubek_std::tensor::ArrivalCounters;

    const ROW: Dimension = Dimension(0);
    const RED: Dimension = Dimension(1);
    const PARTIALS: Dimension = Dimension(2);

    struct Sum2d {
        rows: usize,
        cols: usize,
    }

    impl Composable for Sum2d {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            let f32_e = ElemType::Float(FloatKind::F32);
            recorder.dims(&[(ROW, self.rows), (RED, self.cols)]);
            let input = recorder.input(&[ROW, RED]);
            let out =
                recorder.reduce_into(input, Algebra::Monoid(Monoid::Sum), &[RED], &[ROW], None);
            recorder.output(out);
            recorder.bind(OperandBindingSpec::plain(input, f32_e));
            recorder.bind(OperandBindingSpec::plain(out, f32_e));
        }
    }

    #[test]
    fn compiled_compose_launch_executes_all_four_scopes_including_self_resetting_hypercube() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let f32_e = ElemType::Float(FloatKind::F32);
        let rows = 8usize;
        let cols = 4096usize;
        let problem = Sum2d { rows, cols };

        let mut settings_list = vec![ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: UnitCompositionSettings::clamped_dispatch_plane(&hw),
            ..UnitCompositionSettings::DEFAULT
        })];
        if hw.plane_dim().is_ok() {
            settings_list.push(ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT));
            settings_list.push(ScopeSettings::Cube(CubeCompositionSettings::DEFAULT));
            if hw.supports_cube_meeting() {
                settings_list.push(ScopeSettings::Hypercube(
                    HypercubeCompositionSettings::DEFAULT,
                ));
            }
        }

        let mut scopes_verified = Vec::new();
        for settings in settings_list {
            let ws_policy = match settings {
                ScopeSettings::Hypercube(_) => WorkspacePolicy::Unbounded,
                _ => WorkspacePolicy::Absent,
            };
            let Ok(prepared) = PreparedLaunch::prepare_composable_with_workspace(
                &hw, &problem, &settings, ws_policy,
            ) else {
                continue;
            };
            let scope = prepared.blueprint().scope();
            let launcher = prepared.launcher(&client).expect("launcher");
            let width = prepared.width();

            let make_input = |val: f32| {
                let h = client.create_from_slice(f32::as_bytes(&vec![val; rows * cols]));
                TensorHandle::new_contiguous([rows, cols], h, f32_e)
            };
            let make_out = || {
                let h = client.create_from_slice(f32::as_bytes(&vec![-99.0f32; rows]));
                TensorHandle::new_contiguous([rows], h, f32_e)
            };

            let in0_t = make_input(1.0);
            let out0_t = make_out();
            let in_bound = launcher
                .arg(in0_t.binding(), f32_e)
                .dimensions(&[ROW, RED])
                .vectorize(width)
                .build()
                .expect("bind in");
            let out_bound = launcher
                .arg(out0_t.binding(), f32_e)
                .dimensions(&[ROW])
                .vectorize(1)
                .build()
                .expect("bind out");
            let (in_tpl, in_arg) = TileTensorTemplate::from_bound(in_bound, f32_e);
            let (out_tpl, out_arg) = TileTensorTemplate::from_bound(out_bound, f32_e);

            if scope == Scope::Hypercube {
                let Some(ws_layout) = prepared.workspace_layout() else {
                    continue;
                };
                let partial_count = prepared.concrete_space().extent(PARTIALS);
                let partials_h = client.empty(rows * partial_count * f32_e.size());
                let partials_t =
                    TensorHandle::new_contiguous([rows, partial_count], partials_h.clone(), f32_e);
                let partials_bound = launcher
                    .arg(partials_t.binding(), f32_e)
                    .dimensions(&[ROW, PARTIALS])
                    .vectorize(1)
                    .build()
                    .expect("bind partials");
                let (partials_tpl, partials_arg) =
                    TileTensorTemplate::from_bound(partials_bound, f32_e);

                let arrival_count = ws_layout.arrival_count.max(rows);
                let arrivals_h =
                    client.create_from_slice(u32::as_bytes(&vec![0u32; arrival_count]));
                let arrivals_counters = ArrivalCounters::new(arrivals_h.clone(), arrival_count);
                let arrivals_arg = arrivals_counters.into_arg();

                let part_count = partial_count as u32;
                let value_count = cols as u32;
                let compiled = CompiledComposeLaunch::<PreparedTileDestination>::prepare(
                    &client,
                    &prepared,
                    launcher.clone(),
                    LaunchOperands {
                        partitioning: launcher.partitioning_arg(),
                        operands: KernelOperandsLaunch::one_input_with_two_u32_scalars(
                            in_arg,
                            part_count,
                            value_count,
                        ),
                        elements: [f32_e; 4],
                        output_width_count: width,
                    },
                    None,
                    out_arg,
                    HypercubeMergeArgs {
                        aux_out0: None,
                        aux_out1: None,
                        slots: Some(partials_arg),
                        arrivals: Some(arrivals_arg),
                        raw_outputs: None,
                    },
                )
                .expect("compile hypercube compose launch");

                // Launch twice reusing the EXACT SAME pre-zeroed `arrivals_h` without re-zeroing
                // to verify self-resetting `ArrivalCounters::into_arg()` behavior.
                for val in [1.5f32, 2.25f32] {
                    let in_t = make_input(val);
                    let out_t = make_out();
                    let in_rebound = in_tpl
                        .rebind_handle(in_t.handle.clone())
                        .expect("rebind in");
                    let out_rebound = out_tpl
                        .rebind_handle(out_t.handle.clone())
                        .expect("rebind out");
                    let partials_rebound = partials_tpl
                        .rebind_handle(partials_h.clone())
                        .expect("rebind partials");
                    let arrivals_rebound =
                        ArrivalCounters::new(arrivals_h.clone(), arrival_count).into_arg();
                    unsafe {
                        compiled
                            .launch(
                                &client,
                                KernelOperandsLaunch::one_input_with_two_u32_scalars(
                                    in_rebound,
                                    part_count,
                                    value_count,
                                ),
                                None,
                                out_rebound,
                                CompiledHypercubeArgs::last_arrival(
                                    partials_rebound,
                                    arrivals_rebound,
                                ),
                            )
                            .expect("warm hypercube launch");
                    }
                    let got = client.read_one(out_t.handle).expect("read out");
                    let vals = f32::from_bytes(&got);
                    let expected = val * cols as f32;
                    for &v in vals {
                        assert!(
                            (v - expected).abs() < 1e-2,
                            "hypercube expected {expected}, got {v}"
                        );
                    }
                }
                let final_counters = client.read_one(arrivals_h).expect("read counters");
                assert!(
                    u32::from_bytes(&final_counters).iter().all(|&c| c == 0),
                    "arrival counters must self-reset to 0"
                );
                scopes_verified.push(scope);
                continue;
            }

            let compiled = CompiledComposeLaunch::<PreparedTileDestination>::prepare(
                &client,
                &prepared,
                launcher.clone(),
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands: KernelOperandsLaunch::one_input(in_arg),
                    elements: [f32_e; 4],
                    output_width_count: width,
                },
                None,
                out_arg,
                HypercubeMergeArgs::empty(),
            )
            .expect("compile prepared compose launch");

            for val in [1.5f32, -2.0f32] {
                let in_t = make_input(val);
                let out_t = make_out();
                let in_rebound = in_tpl
                    .rebind_handle(in_t.handle.clone())
                    .expect("rebind in");
                let out_rebound = out_tpl
                    .rebind_handle(out_t.handle.clone())
                    .expect("rebind out");
                unsafe {
                    compiled
                        .launch(
                            &client,
                            KernelOperandsLaunch::one_input(in_rebound),
                            None,
                            out_rebound,
                            CompiledHypercubeArgs::empty(),
                        )
                        .expect("warm launch");
                }
                let got = client.read_one(out_t.handle).expect("read out");
                let vals = f32::from_bytes(&got);
                let expected = val * cols as f32;
                for &v in vals {
                    assert!(
                        (v - expected).abs() < 1e-2,
                        "scope={scope:?} expected {expected}, got {v}"
                    );
                }
            }
            scopes_verified.push(scope);
        }

        assert!(
            scopes_verified.contains(&Scope::Unit),
            "Unit scope must be verified"
        );
        if hw.plane_dim().is_ok() {
            assert!(
                scopes_verified.contains(&Scope::Plane) && scopes_verified.contains(&Scope::Cube),
                "Plane and Cube scopes must be verified; got {scopes_verified:?}"
            );
        }
        if hw.supports_cube_meeting() {
            assert!(
                scopes_verified.contains(&Scope::Hypercube),
                "Hypercube scope must be verified; got {scopes_verified:?}"
            );
        }
    }
}
