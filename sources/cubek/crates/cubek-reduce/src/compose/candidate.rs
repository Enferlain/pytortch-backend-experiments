//! Opaque composed-reduction candidate enumeration, preparation, estimation, and launch.

use crate::PrepareLaunchError;
use crate::compose::kernels::{
    cube_compose_held_kernel, cube_compose_streaming_kernel, cube_groups_compose_held_kernel,
    cube_groups_compose_streaming_kernel, plane_compose_held_kernel,
    plane_compose_streaming_kernel, unit_compose_held_kernel, unit_compose_streaming_kernel,
};
use crate::compose::{
    ComposeBlueprint, ComposeBlueprintKind, ComposeMode, ComposePrepared, ComposeRoutineProblem,
};
use cubecl::client::Client;
use cubecl::prelude::LaunchArg;
use cubecl::server::PreparedKernel;
use cubecl::tile::launch::Decline;
use cubecl::{CubeCount, CubeDim};
use cubek_microkernel::compose::{
    ComposeHeldShape, ComposeProgram, GroupReduce, ReduceItemKind,
    cube_compose_shared_bytes_for_spec,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubeFootprint, CubeStaging, GlobalStream, KernelEstimate, UnitWork,
};
use cubek_std::routine::{EstimatedProblem, LaunchSettings};

/// Sub-plane power-of-two `CubeGroups` unit counts listed and selectable for a device whose
/// committed plane width is `lanes`. Shared between [`ComposeCandidate::list`] and
/// [`select`](crate::compose::select) so `select_by_rule` only ever picks listed candidates.
pub(crate) fn sub_plane_group_units(lanes: usize) -> &'static [usize] {
    if lanes >= 32 {
        &[2, 4, 8, 16]
    } else if lanes >= 16 {
        &[2, 4, 8]
    } else if lanes >= 8 {
        &[2, 4]
    } else if lanes >= 4 {
        &[2]
    } else {
        &[]
    }
}

/// Portable `Halving` `CubeGroups` unit counts listed on devices without a committed plane width.
pub(crate) const HALVING_GROUP_UNITS: &[usize] = &[16, 64, 256];

/// Internal routine + setting identity carried by a [`ComposeCandidate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ComposeSetting {
    UnitHeld { units_per_cube: usize },
    UnitStreaming { units_per_cube: usize },
    CubeGroupsHeld { units: usize },
    CubeGroupsStreaming { units: usize },
    PlaneHeld { planes_per_cube: usize },
    PlaneStreaming { planes_per_cube: usize },
    CubeHeld { planes: usize },
    CubeStreaming { planes: usize },
}

impl ComposeSetting {
    fn format_name(self) -> String {
        match self {
            Self::UnitHeld { units_per_cube } => {
                format!("unit-held units_per_cube={units_per_cube}")
            }
            Self::UnitStreaming { units_per_cube } => {
                format!("unit-streaming units_per_cube={units_per_cube}")
            }
            Self::CubeGroupsHeld { units } => format!("cube-groups-held units={units}"),
            Self::CubeGroupsStreaming { units } => format!("cube-groups-streaming units={units}"),
            Self::PlaneHeld { planes_per_cube } => {
                format!("plane-held planes_per_cube={planes_per_cube}")
            }
            Self::PlaneStreaming { planes_per_cube } => {
                format!("plane-streaming planes_per_cube={planes_per_cube}")
            }
            Self::CubeHeld { planes } => format!("cube-held planes={planes}"),
            Self::CubeStreaming { planes } => format!("cube-streaming planes={planes}"),
        }
    }

    pub(crate) fn is_held(self) -> bool {
        matches!(
            self,
            Self::UnitHeld { .. }
                | Self::CubeGroupsHeld { .. }
                | Self::PlaneHeld { .. }
                | Self::CubeHeld { .. }
        )
    }
}

/// An opaque composed-reduction candidate listed for a specific [`Hardware`]: any of the four
/// cooperative row-ownership routines (`Unit`, `CubeGroups`, `Plane`, `Cube`) in either `HeldRow`
/// (register-held) or `Streaming` (re-read) mode.
#[derive(Debug, Clone)]
pub struct ComposeCandidate {
    hw: Hardware,
    pub(crate) setting: ComposeSetting,
    name: String,
}

impl ComposeCandidate {
    pub(crate) fn new(hw: Hardware, setting: ComposeSetting) -> Self {
        let name = setting.format_name();
        Self { hw, setting, name }
    }

    /// Lists every composed-reduction candidate valid for `hw`'s architectural features:
    /// `Unit`, `CubeGroups`, `Plane`, and `Cube`, each in both `HeldRow` and `Streaming` modes.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let mut out = Vec::new();
        let unit_cube = 128usize
            .min(hw.properties.hardware.max_units_per_cube as usize)
            .max(1);
        out.push(Self::new(
            hw.clone(),
            ComposeSetting::UnitHeld {
                units_per_cube: unit_cube,
            },
        ));
        out.push(Self::new(
            hw.clone(),
            ComposeSetting::UnitStreaming {
                units_per_cube: unit_cube,
            },
        ));

        let group_units = match hw.plane_dim() {
            Ok(lanes) => sub_plane_group_units(lanes as usize),
            Err(_) => HALVING_GROUP_UNITS,
        };
        for &units in group_units {
            out.push(Self::new(
                hw.clone(),
                ComposeSetting::CubeGroupsHeld { units },
            ));
            out.push(Self::new(
                hw.clone(),
                ComposeSetting::CubeGroupsStreaming { units },
            ));
        }

        if let Ok(lanes) = hw.plane_dim() {
            let max_planes = (hw.properties.hardware.max_units_per_cube / lanes.max(1)) as usize;
            for &planes_per_cube in &[4usize, 8] {
                if planes_per_cube <= max_planes {
                    out.push(Self::new(
                        hw.clone(),
                        ComposeSetting::PlaneHeld { planes_per_cube },
                    ));
                    out.push(Self::new(
                        hw.clone(),
                        ComposeSetting::PlaneStreaming { planes_per_cube },
                    ));
                }
            }
            for &planes in &[2usize, 4, 8, 16, 32] {
                if planes <= max_planes && planes.next_power_of_two() <= lanes as usize {
                    out.push(Self::new(hw.clone(), ComposeSetting::CubeHeld { planes }));
                    out.push(Self::new(
                        hw.clone(),
                        ComposeSetting::CubeStreaming { planes },
                    ));
                }
            }
        }

        out
    }

    /// Opaque candidate name selected by CubeK's zero-tuning rule for `problem` on `hw`.
    pub fn select_by_rule(hw: &Hardware, problem: &ComposeRoutineProblem) -> Option<String> {
        crate::compose::select::select_candidate_name(hw, problem)
    }

    /// Opaque candidate name (unique per routine + setting).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether this candidate retains cross-stage live values in `HeldRow` registers.
    pub fn is_held(&self) -> bool {
        self.setting.is_held()
    }

    /// Prepares this candidate for `problem` on the hardware it was listed for, returning a
    /// [`ComposePrepared`] or the [`Decline`] reason.
    pub fn try_prepare_problem(
        &self,
        problem: &ComposeRoutineProblem,
    ) -> Result<ComposePrepared, Decline> {
        prepare_setting(&self.hw, problem, self.setting)
    }

    /// Analytical [`KernelEstimate`] for `problem`, or `None` if this candidate declines it.
    pub fn estimate_problem(&self, problem: &ComposeRoutineProblem) -> Option<KernelEstimate> {
        let prepared = self.try_prepare_problem(problem).ok()?;
        Some(estimate_prepared(problem, &prepared))
    }

    /// Prepares and launches this candidate for `problem` on `client`, invoking the caller's
    /// program-argument builder with the [`ComposePrepared`] launch parameters (chosen
    /// `lane_count`, `is_held`, etc.).
    pub fn launch<P: ComposeProgram>(
        &self,
        client: &Client,
        problem: &ComposeRoutineProblem,
        program: impl FnOnce(&ComposePrepared) -> <P::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let prepared = self.try_prepare_problem(problem)?;
        let rows = problem.row_count();
        let lane_count = prepared.lane_count();
        let lines_per_row = problem.lines_per_row(lane_count);
        let reduced_extent = problem.reduced_extent();
        let program_arg = program(&prepared);
        let launch = prepared.launch();
        let bp = prepared.blueprint();
        let spec = bp.spec.clone();

        // SAFETY: `prepare_setting` validated cube/grid limits, shared-memory budgets, and
        // alignment; stage kernels guard out-of-range rows and tail lines against `rows` and
        // `lines_per_row`.
        unsafe {
            match (bp.kind, bp.mode) {
                (ComposeBlueprintKind::Unit { units_per_cube }, ComposeMode::Held(shape)) => {
                    unit_compose_held_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        units_per_cube,
                        shape,
                        spec,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Unit { units_per_cube }, ComposeMode::Streaming) => {
                    unit_compose_streaming_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        units_per_cube,
                        spec,
                        bp.accumulator,
                    );
                }
                (
                    ComposeBlueprintKind::Plane {
                        planes_per_cube, ..
                    },
                    ComposeMode::Held(shape),
                ) => {
                    plane_compose_held_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        planes_per_cube,
                        shape,
                        spec,
                        bp.accumulator,
                    );
                }
                (
                    ComposeBlueprintKind::Plane {
                        lanes,
                        planes_per_cube,
                    },
                    ComposeMode::Streaming,
                ) => {
                    plane_compose_streaming_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        lanes,
                        planes_per_cube,
                        spec,
                        bp.accumulator,
                    );
                }
                (
                    ComposeBlueprintKind::CubeGroups {
                        groups,
                        group_reduce,
                        ..
                    },
                    ComposeMode::Held(shape),
                ) => {
                    cube_groups_compose_held_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        shape,
                        groups,
                        group_reduce,
                        spec,
                        bp.accumulator,
                    );
                }
                (
                    ComposeBlueprintKind::CubeGroups {
                        units,
                        groups,
                        group_reduce,
                    },
                    ComposeMode::Streaming,
                ) => {
                    cube_groups_compose_streaming_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        units,
                        groups,
                        group_reduce,
                        spec,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Cube { lanes, planes }, ComposeMode::Held(shape)) => {
                    cube_compose_held_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        lanes,
                        planes,
                        shape,
                        spec,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Cube { lanes, planes }, ComposeMode::Streaming) => {
                    cube_compose_streaming_kernel::launch_unchecked::<P>(
                        client,
                        launch.cube_count.clone(),
                        launch.cube_dim,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        lanes,
                        planes,
                        spec,
                        bp.accumulator,
                    );
                }
            }
        }
        Ok(())
    }

    /// Prepares this candidate for `problem` on `client`, running candidate
    /// preparation and kernel compilation/loading once.
    ///
    /// The returned [`PreparedComposeLaunch`] reuses the prepared blueprint and
    /// [`PreparedKernel`] across launches while rebinding fresh runtime buffers,
    /// runtime computation scalars (through `P::Arg`), and — when compiled without
    /// `static_sizes` — dynamic row counts / grids.
    pub fn prepare_launch<P: ComposeProgram>(
        &self,
        client: &Client,
        problem: &ComposeRoutineProblem,
        program: impl FnOnce(&ComposePrepared) -> <P::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<PreparedComposeLaunch<P>, PrepareLaunchError> {
        let prepared = self.try_prepare_problem(problem)?;
        let rows = problem.row_count();
        let lane_count = prepared.lane_count();
        let lines_per_row = problem.lines_per_row(lane_count);
        let reduced_extent = problem.reduced_extent();
        let program_arg = program(&prepared);
        let launch = prepared.launch();
        let bp = prepared.blueprint();
        let spec = bp.spec.clone();

        let kernel = match (bp.kind, bp.mode) {
            (ComposeBlueprintKind::Unit { units_per_cube }, ComposeMode::Held(shape)) => {
                unit_compose_held_kernel::prepare_unchecked::<P>(
                    client,
                    launch.cube_dim,
                    lane_count,
                    program_arg,
                    rows,
                    lines_per_row,
                    reduced_extent,
                    units_per_cube,
                    shape,
                    spec,
                    bp.accumulator,
                )?
            }
            (ComposeBlueprintKind::Unit { units_per_cube }, ComposeMode::Streaming) => {
                unit_compose_streaming_kernel::prepare_unchecked::<P>(
                    client,
                    launch.cube_dim,
                    lane_count,
                    program_arg,
                    rows,
                    lines_per_row,
                    reduced_extent,
                    units_per_cube,
                    spec,
                    bp.accumulator,
                )?
            }
            (
                ComposeBlueprintKind::Plane {
                    planes_per_cube, ..
                },
                ComposeMode::Held(shape),
            ) => plane_compose_held_kernel::prepare_unchecked::<P>(
                client,
                launch.cube_dim,
                lane_count,
                program_arg,
                rows,
                lines_per_row,
                reduced_extent,
                planes_per_cube,
                shape,
                spec,
                bp.accumulator,
            )?,
            (
                ComposeBlueprintKind::Plane {
                    lanes,
                    planes_per_cube,
                },
                ComposeMode::Streaming,
            ) => plane_compose_streaming_kernel::prepare_unchecked::<P>(
                client,
                launch.cube_dim,
                lane_count,
                program_arg,
                rows,
                lines_per_row,
                reduced_extent,
                lanes,
                planes_per_cube,
                spec,
                bp.accumulator,
            )?,
            (
                ComposeBlueprintKind::CubeGroups {
                    groups,
                    group_reduce,
                    ..
                },
                ComposeMode::Held(shape),
            ) => cube_groups_compose_held_kernel::prepare_unchecked::<P>(
                client,
                launch.cube_dim,
                lane_count,
                program_arg,
                rows,
                lines_per_row,
                reduced_extent,
                shape,
                groups,
                group_reduce,
                spec,
                bp.accumulator,
            )?,
            (
                ComposeBlueprintKind::CubeGroups {
                    units,
                    groups,
                    group_reduce,
                },
                ComposeMode::Streaming,
            ) => cube_groups_compose_streaming_kernel::prepare_unchecked::<P>(
                client,
                launch.cube_dim,
                lane_count,
                program_arg,
                rows,
                lines_per_row,
                reduced_extent,
                units,
                groups,
                group_reduce,
                spec,
                bp.accumulator,
            )?,
            (ComposeBlueprintKind::Cube { lanes, planes }, ComposeMode::Held(shape)) => {
                cube_compose_held_kernel::prepare_unchecked::<P>(
                    client,
                    launch.cube_dim,
                    lane_count,
                    program_arg,
                    rows,
                    lines_per_row,
                    reduced_extent,
                    lanes,
                    planes,
                    shape,
                    spec,
                    bp.accumulator,
                )?
            }
            (ComposeBlueprintKind::Cube { lanes, planes }, ComposeMode::Streaming) => {
                cube_compose_streaming_kernel::prepare_unchecked::<P>(
                    client,
                    launch.cube_dim,
                    lane_count,
                    program_arg,
                    rows,
                    lines_per_row,
                    reduced_extent,
                    lanes,
                    planes,
                    spec,
                    bp.accumulator,
                )?
            }
        };

        Ok(PreparedComposeLaunch {
            prepared,
            kernel,
            max_cube_count_x: self.hw.properties.hardware.max_cube_count.0.max(1) as usize,
            max_cube_count_y: self.hw.properties.hardware.max_cube_count.1.max(1),
            initial_rows: rows,
            initial_lines_per_row: lines_per_row,
            initial_reduced_extent: reduced_extent,
            _program: core::marker::PhantomData,
        })
    }
}

/// Reusable prepared launch for a [`ComposeCandidate`] and [`ComposeProgram`] `P`.
///
/// Reuses the prepared blueprint, vectorization, launch geometry, and compiled
/// [`PreparedKernel`] across calls while rebinding runtime buffer handles, runtime
/// computation scalars (through `P::Arg`), and — when prepared without `static_sizes`
/// — dynamic row counts and compatible reduced extents.
pub struct PreparedComposeLaunch<P: ComposeProgram> {
    prepared: ComposePrepared,
    kernel: PreparedKernel,
    max_cube_count_x: usize,
    max_cube_count_y: u32,
    initial_rows: usize,
    initial_lines_per_row: usize,
    initial_reduced_extent: usize,
    _program: core::marker::PhantomData<fn() -> P>,
}

impl<P: ComposeProgram> Clone for PreparedComposeLaunch<P> {
    fn clone(&self) -> Self {
        Self {
            prepared: self.prepared.clone(),
            kernel: self.kernel.clone(),
            max_cube_count_x: self.max_cube_count_x,
            max_cube_count_y: self.max_cube_count_y,
            initial_rows: self.initial_rows,
            initial_lines_per_row: self.initial_lines_per_row,
            initial_reduced_extent: self.initial_reduced_extent,
            _program: core::marker::PhantomData,
        }
    }
}

impl<P: ComposeProgram> core::fmt::Debug for PreparedComposeLaunch<P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedComposeLaunch")
            .field("prepared", &self.prepared)
            .field("kernel", &self.kernel)
            .field("initial_rows", &self.initial_rows)
            .field("initial_reduced_extent", &self.initial_reduced_extent)
            .finish()
    }
}

impl<P: ComposeProgram> PreparedComposeLaunch<P> {
    /// The prepared blueprint and initial launch settings.
    pub fn prepared(&self) -> &ComposePrepared {
        &self.prepared
    }

    /// The underlying value-owned [`PreparedKernel`].
    pub fn kernel(&self) -> &PreparedKernel {
        &self.kernel
    }

    /// Whether the prepared kernel was compiled with `static_sizes` enabled.
    pub fn is_static_sizes(&self) -> bool {
        self.kernel.kernel_id().static_sizes().is_some()
    }

    /// Row count this launch was prepared with.
    pub fn initial_rows(&self) -> usize {
        self.initial_rows
    }

    /// Reduced extent this launch was prepared with.
    pub fn initial_reduced_extent(&self) -> usize {
        self.initial_reduced_extent
    }

    /// Launches this prepared composed reduction at its prepared geometry with
    /// fresh runtime `program_arg` (buffers and/or runtime computation scalars).
    ///
    /// # Safety
    ///
    /// Warm prepared launches skip reconstructing and comparing `CompilationArg`s
    /// for the generic `P::Arg` operand. The caller must guarantee that:
    /// - `program_arg` matches the exact compilation ABI passed to
    ///   [`ComposeCandidate::prepare_launch`] (identical `#[cube(comptime)]`
    ///   specifications such as `ProgramSpec`, active buffer mappings,
    ///   vectorization widths, scalar slot layouts, buffer/scalar sequence
    ///   lengths, element types, `ComptimeOption` presence, and aliasing), and
    /// - every buffer referenced by `program_arg` is valid, aligned for
    ///   `self.prepared().blueprint().lane_count`, and large enough to cover
    ///   `(self.initial_rows(), self.initial_reduced_extent())`.
    pub unsafe fn launch(&self, client: &Client, program_arg: <P::Arg as LaunchArg>::RuntimeArg) {
        // SAFETY: caller upholds the prepared ABI and buffer validity contract above.
        unsafe {
            self.dispatch_raw(
                client,
                self.prepared.launch().cube_count.clone(),
                self.initial_rows,
                self.initial_lines_per_row,
                self.initial_reduced_extent,
                program_arg,
            );
        }
    }

    /// Launches this prepared composed reduction with an updated runtime `rows`
    /// count, recomputing `CubeCount` from the prepared topology's `rows_per_cube`.
    ///
    /// Refuses with [`Decline::Unserved`] if `rows == 0`, if the grid exceeds 2D
    /// grid capacity, or if this launch was compiled with `static_sizes` and
    /// `rows != self.initial_rows()`.
    ///
    /// # Safety
    ///
    /// Same ABI contract as [`Self::launch`]: `program_arg` must match the exact
    /// compilation ABI passed to [`ComposeCandidate::prepare_launch`] (identical
    /// comptime specs, sequence lengths, element types, vector widths, and
    /// aliasing), and every referenced buffer must be valid, aligned for
    /// `self.prepared().blueprint().lane_count`, and large enough for
    /// `(rows, self.initial_reduced_extent())`.
    pub unsafe fn launch_with_rows(
        &self,
        client: &Client,
        rows: usize,
        program_arg: <P::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        if rows == 0 {
            return Err(Decline::Unserved {
                why: "composed reduction requires at least one row",
            });
        }
        if self.is_static_sizes() && rows != self.initial_rows {
            return Err(Decline::Unserved {
                why: "static_sizes prepared composed launch cannot change row count",
            });
        }
        let cube_count = if rows == self.initial_rows {
            self.prepared.launch().cube_count.clone()
        } else {
            let cubes = rows.div_ceil(self.prepared.blueprint().rows_per_cube());
            cube_count_for_limits(self.max_cube_count_x, self.max_cube_count_y, cubes)?
        };
        // SAFETY: caller upholds the prepared ABI and buffer validity contract above.
        unsafe {
            self.dispatch_raw(
                client,
                cube_count,
                rows,
                self.initial_lines_per_row,
                self.initial_reduced_extent,
                program_arg,
            );
        }
        Ok(())
    }

    /// Launches this prepared composed reduction with updated runtime
    /// `(rows, reduced_extent)` when compatible with the prepared blueprint.
    ///
    /// Refuses with [`Decline::Unserved`] if extents are zero, if `static_sizes`
    /// is enabled and extents changed, if `reduced_extent` is not a multiple of
    /// `lane_count` when vectorized, or if a `HeldRow` kernel's compiled
    /// [`ComposeHeldShape`] cannot legally cover `lines_per_row`.
    ///
    /// # Safety
    ///
    /// Same ABI contract as [`Self::launch`]: `program_arg` must match the exact
    /// compilation ABI passed to [`ComposeCandidate::prepare_launch`] (identical
    /// comptime specs, sequence lengths, element types, vector widths, and
    /// aliasing), and every referenced buffer must be valid, aligned for
    /// `self.prepared().blueprint().lane_count`, and large enough for
    /// `(rows, reduced_extent)`.
    pub unsafe fn launch_dynamic(
        &self,
        client: &Client,
        rows: usize,
        reduced_extent: usize,
        program_arg: <P::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        if rows == 0 || reduced_extent == 0 {
            return Err(Decline::Unserved {
                why: "composed reduction requires non-empty outer and reduction extents",
            });
        }
        if self.is_static_sizes()
            && (rows != self.initial_rows || reduced_extent != self.initial_reduced_extent)
        {
            return Err(Decline::Unserved {
                why: "static_sizes prepared composed launch cannot change extents",
            });
        }
        let bp = self.prepared.blueprint();
        if bp.spec.has_indexed() && reduced_extent >= u32::MAX as usize {
            return Err(Decline::Unserved {
                why: "indexed composed reduction requires reduced_extent < u32::MAX",
            });
        }
        let lane_count = bp.lane_count.max(1);
        let lines_per_row = if reduced_extent == self.initial_reduced_extent {
            self.initial_lines_per_row
        } else {
            if lane_count > 1 && !reduced_extent.is_multiple_of(lane_count) {
                return Err(Decline::Unserved {
                    why: "dynamic reduced_extent is not aligned to prepared vector lane_count",
                });
            }
            let lines = reduced_extent.div_ceil(lane_count);
            if let ComposeMode::Held(shape) = bp.mode {
                let capacity = shape.lines_per_unit * shape.units;
                if shape.exact_multiple {
                    if lines != capacity {
                        return Err(Decline::Unserved {
                            why: "exact-multiple HeldRow prepared kernel requires matching lines_per_row",
                        });
                    }
                } else if lines > capacity {
                    return Err(Decline::Unserved {
                        why: "dynamic reduced_extent exceeds prepared HeldRow lines_per_unit capacity",
                    });
                }
            }
            lines
        };
        let cube_count = if rows == self.initial_rows {
            self.prepared.launch().cube_count.clone()
        } else {
            let cubes = rows.div_ceil(bp.rows_per_cube());
            cube_count_for_limits(self.max_cube_count_x, self.max_cube_count_y, cubes)?
        };
        // SAFETY: caller upholds the prepared ABI and buffer validity contract above.
        unsafe {
            self.dispatch_raw(
                client,
                cube_count,
                rows,
                lines_per_row,
                reduced_extent,
                program_arg,
            );
        }
        Ok(())
    }

    unsafe fn dispatch_raw(
        &self,
        client: &Client,
        cube_count: CubeCount,
        rows: usize,
        lines_per_row: usize,
        reduced_extent: usize,
        program_arg: <P::Arg as LaunchArg>::RuntimeArg,
    ) {
        let bp = self.prepared.blueprint();
        let lane_count = bp.lane_count;
        // SAFETY: `prepare_launch` validated the blueprint, shared-memory budget,
        // and alignment; dynamic callers validated non-zero extents, grid limits,
        // vector divisibility, and HeldRow capacity above.
        unsafe {
            match (bp.kind, bp.mode) {
                (ComposeBlueprintKind::Unit { .. }, ComposeMode::Held(_)) => {
                    unit_compose_held_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Unit { .. }, ComposeMode::Streaming) => {
                    unit_compose_streaming_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Plane { .. }, ComposeMode::Held(_)) => {
                    plane_compose_held_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Plane { .. }, ComposeMode::Streaming) => {
                    plane_compose_streaming_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::CubeGroups { .. }, ComposeMode::Held(_)) => {
                    cube_groups_compose_held_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::CubeGroups { .. }, ComposeMode::Streaming) => {
                    cube_groups_compose_streaming_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Cube { .. }, ComposeMode::Held(_)) => {
                    cube_compose_held_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
                (ComposeBlueprintKind::Cube { .. }, ComposeMode::Streaming) => {
                    cube_compose_streaming_kernel::launch_prepared_unchecked::<P>(
                        client,
                        &self.kernel,
                        cube_count,
                        lane_count,
                        program_arg,
                        rows,
                        lines_per_row,
                        reduced_extent,
                        bp.accumulator,
                    );
                }
            }
        }
    }
}

impl core::fmt::Display for ComposeCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.name)
    }
}

/// Builds a 1D (or 2D when `cubes > max_cube_count.0`) [`CubeCount`] for `cubes` total cubes.
fn cube_count_for(hw: &Hardware, cubes: usize) -> Result<CubeCount, Decline> {
    let max_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
    let max_y = hw.properties.hardware.max_cube_count.1.max(1);
    cube_count_for_limits(max_x, max_y, cubes)
}

fn cube_count_for_limits(max_x: usize, max_y: u32, cubes: usize) -> Result<CubeCount, Decline> {
    if cubes == 0 {
        return Err(Decline::Unserved {
            why: "composed reduction requires at least one row",
        });
    }
    if cubes <= max_x {
        Ok(CubeCount::new_1d(cubes as u32))
    } else {
        let gy = u32::try_from(cubes.div_ceil(max_x)).map_err(|_| Decline::Unserved {
            why: "composed reduction cube count exceeds 2D grid capacity",
        })?;
        if gy > max_y {
            return Err(Decline::Unserved {
                why: "composed reduction cube count exceeds 2D grid capacity",
            });
        }
        Ok(CubeCount::new_2d(max_x as u32, gy))
    }
}

/// Validates and prepares one [`ComposeSetting`] against `problem` on `hw`.
pub(crate) fn prepare_setting(
    hw: &Hardware,
    problem: &ComposeRoutineProblem,
    setting: ComposeSetting,
) -> Result<ComposePrepared, Decline> {
    let rows = problem.row_count();
    let reduced_extent = problem.reduced_extent();
    if rows == 0 || reduced_extent == 0 {
        return Err(Decline::Unserved {
            why: "composed reduction requires non-empty outer and reduction extents",
        });
    }
    if !problem.is_innermost_reduction_contiguous() {
        return Err(Decline::Unserved {
            why: "composed reduction requires a contiguous innermost reduction axis (stride == 1)",
        });
    }
    let spec = &problem.spec;
    if spec.barriers.is_empty() {
        return Err(Decline::Unserved {
            why: "composed reduction requires at least one reduction barrier",
        });
    }
    if spec.has_indexed() && reduced_extent >= u32::MAX as usize {
        return Err(Decline::Unserved {
            why: "indexed composed reduction requires reduced_extent < u32::MAX",
        });
    }
    for barrier in &spec.barriers {
        if barrier.items.is_empty() {
            return Err(Decline::Unserved {
                why: "composed reduction barrier must contain at least one reduction item",
            });
        }
        if barrier
            .outer_word_offset
            .saturating_add(barrier.outer_live_words)
            > spec.total_outer_live_words
        {
            return Err(Decline::Unserved {
                why: "barrier outer broadcast slice exceeds total_outer_live_words",
            });
        }
        for item in &barrier.items {
            match item.kind {
                ReduceItemKind::Scalar(op) => {
                    if item.input_arity != 1
                        || item.accumulator_state_arity != 1
                        || item.result_arity != 1
                    {
                        return Err(Decline::Unserved {
                            why: "scalar reduction items require input_arity == 1, accumulator_state_arity == 1, and result_arity == 1",
                        });
                    }
                    if op.carrier().carries_indices() || op.written_per_row() != 1 {
                        return Err(Decline::Unserved {
                            why: "composed reduction scalar items support single-value carriers only (use ArgMax/ArgMin item kinds for indexed reductions)",
                        });
                    }
                    crate::kernels::ReducePlanner::check_operation_accumulator(
                        op,
                        problem.accumulator,
                    )?;
                }
                ReduceItemKind::WelfordReduce => {
                    if !problem.accumulator.is_float() {
                        return Err(Decline::Unserved {
                            why: "Welford composed reduction requires a floating-point accumulator",
                        });
                    }
                    if item.input_arity != 1
                        || item.accumulator_state_arity != 3
                        || item.result_arity != 3
                    {
                        return Err(Decline::Unserved {
                            why: "WelfordReduce requires input_arity == 1, accumulator_state_arity == 3, and result_arity == 3",
                        });
                    }
                }
                ReduceItemKind::WelfordCombine => {
                    if !problem.accumulator.is_float() {
                        return Err(Decline::Unserved {
                            why: "Welford composed reduction requires a floating-point accumulator",
                        });
                    }
                    if item.input_arity != 3
                        || item.accumulator_state_arity != 3
                        || item.result_arity != 3
                    {
                        return Err(Decline::Unserved {
                            why: "WelfordCombine requires input_arity == 3, accumulator_state_arity == 3, and result_arity == 3",
                        });
                    }
                }
                ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                    if item.input_arity != 1
                        || item.accumulator_state_arity != 2
                        || item.result_arity != 1
                    {
                        return Err(Decline::Unserved {
                            why: "ArgMax/ArgMin requires input_arity == 1, accumulator_state_arity == 2, and result_arity == 1",
                        });
                    }
                }
                ReduceItemKind::OnlineSoftmaxReduce => {
                    if !problem.accumulator.is_float() {
                        return Err(Decline::Unserved {
                            why: "OnlineSoftmaxReduce composed reduction requires a floating-point accumulator",
                        });
                    }
                    if item.input_arity != 1
                        || item.accumulator_state_arity != 2
                        || item.result_arity != 2
                    {
                        return Err(Decline::Unserved {
                            why: "OnlineSoftmaxReduce requires input_arity == 1, accumulator_state_arity == 2, and result_arity == 2",
                        });
                    }
                }
                ReduceItemKind::OnlineSoftmaxCombine => {
                    if !problem.accumulator.is_float() {
                        return Err(Decline::Unserved {
                            why: "OnlineSoftmaxCombine composed reduction requires a floating-point accumulator",
                        });
                    }
                    if item.input_arity != 2
                        || item.accumulator_state_arity != 2
                        || item.result_arity != 2
                    {
                        return Err(Decline::Unserved {
                            why: "OnlineSoftmaxCombine requires input_arity == 2, accumulator_state_arity == 2, and result_arity == 2",
                        });
                    }
                }
            }
        }
    }

    let lane_count = problem.vector_size(hw);
    let lines_per_row = problem.lines_per_row(lane_count);
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let max_results = spec.max_result_arity();
    let max_indices = spec.max_index_arity();
    let max_bcast = spec.max_broadcast_words();
    let held_regs_per_elem = problem
        .retention
        .held_regs_per_elem(problem.storage_elem.size());
    let acc_regs_per_lane =
        u32::try_from(problem.accumulator.size().div_ceil(4).max(1)).unwrap_or(u32::MAX);
    let make_bp = |kind: ComposeBlueprintKind, mode: ComposeMode| ComposeBlueprint {
        kind,
        lane_count,
        mode,
        spec: spec.clone(),
        accumulator: problem.accumulator,
    };

    match setting {
        ComposeSetting::UnitHeld { units_per_cube } => {
            if units_per_cube == 0 || units_per_cube > max_units {
                return Err(Decline::Unserved {
                    why: "units_per_cube exceeds device max_units_per_cube",
                });
            }
            let shape = ComposeHeldShape::fit_for_spec(
                hw,
                lines_per_row,
                1,
                units_per_cube,
                lane_count,
                held_regs_per_elem,
                acc_regs_per_lane,
                spec,
            )
            .ok_or(Decline::Unserved {
                why: "row exceeds HeldRow per-unit line or register budget",
            })?;
            let cubes = rows.div_ceil(units_per_cube);
            let launch = LaunchSettings {
                cube_dim: CubeDim::new_1d(units_per_cube as u32),
                cube_count: cube_count_for(hw, cubes)?,
                vectors: (),
            }
            .validate(hw)?;
            Ok(ComposePrepared::new(
                make_bp(
                    ComposeBlueprintKind::Unit { units_per_cube },
                    ComposeMode::Held(shape),
                ),
                launch,
                0,
            ))
        }
        ComposeSetting::UnitStreaming { units_per_cube } => {
            if units_per_cube == 0 || units_per_cube > max_units {
                return Err(Decline::Unserved {
                    why: "units_per_cube exceeds device max_units_per_cube",
                });
            }
            if !ComposeHeldShape::fits_streaming_registers(
                hw,
                units_per_cube,
                lane_count,
                acc_regs_per_lane,
                spec,
            ) {
                return Err(Decline::Unserved {
                    why: "coupled streaming accumulators exceed per-unit register budget",
                });
            }
            let cubes = rows.div_ceil(units_per_cube);
            let launch = LaunchSettings {
                cube_dim: CubeDim::new_1d(units_per_cube as u32),
                cube_count: cube_count_for(hw, cubes)?,
                vectors: (),
            }
            .validate(hw)?;
            Ok(ComposePrepared::new(
                make_bp(
                    ComposeBlueprintKind::Unit { units_per_cube },
                    ComposeMode::Streaming,
                ),
                launch,
                0,
            ))
        }
        ComposeSetting::CubeGroupsHeld { units }
        | ComposeSetting::CubeGroupsStreaming { units } => {
            if !units.is_power_of_two() || units < 2 || units > max_units {
                return Err(Decline::Unserved {
                    why: "cube-groups requires power-of-two units in 2..=max_units_per_cube",
                });
            }
            let group_reduce = GroupReduce::of(hw, units);
            let groups = match (group_reduce, hw.plane_dim()) {
                (GroupReduce::Shuffles, Ok(lanes)) => {
                    let lanes = lanes as usize;
                    if units >= lanes || !lanes.is_multiple_of(units) {
                        return Err(Decline::Unserved {
                            why: "cube-groups shuffles require sub-plane units dividing plane_dim",
                        });
                    }
                    // Whole warps per cube (target 128 threads, at least 1 full warp).
                    let target_units = 128usize.min(max_units).max(lanes);
                    let warps = (target_units / lanes).max(1);
                    warps * (lanes / units)
                }
                _ => (128usize.min(max_units) / units).max(1),
            };
            let shared_memory = groups
                * group_reduce.shared_bytes_per_group_for_spec(
                    units,
                    max_results,
                    problem.accumulator.size(),
                    max_indices,
                    max_bcast,
                );
            if shared_memory > hw.shared_memory_budget() {
                return Err(Decline::Unserved {
                    why: "cube-groups shared memory exceeds device budget",
                });
            }
            let mode = if setting.is_held() {
                let shape = ComposeHeldShape::fit_for_spec(
                    hw,
                    lines_per_row,
                    units,
                    units * groups,
                    lane_count,
                    held_regs_per_elem,
                    acc_regs_per_lane,
                    spec,
                )
                .ok_or(Decline::Unserved {
                    why: "row exceeds HeldRow per-unit line or register budget",
                })?;
                ComposeMode::Held(shape)
            } else {
                if !ComposeHeldShape::fits_streaming_registers(
                    hw,
                    units * groups,
                    lane_count,
                    acc_regs_per_lane,
                    spec,
                ) {
                    return Err(Decline::Unserved {
                        why: "coupled streaming accumulators exceed per-unit register budget",
                    });
                }
                ComposeMode::Streaming
            };
            let cubes = rows.div_ceil(groups);
            let launch = LaunchSettings {
                cube_dim: CubeDim::new_2d(units as u32, groups as u32),
                cube_count: cube_count_for(hw, cubes)?,
                vectors: (),
            }
            .validate(hw)?;
            Ok(ComposePrepared::new(
                make_bp(
                    ComposeBlueprintKind::CubeGroups {
                        units,
                        groups,
                        group_reduce,
                    },
                    mode,
                ),
                launch,
                shared_memory,
            ))
        }
        ComposeSetting::PlaneHeld { planes_per_cube }
        | ComposeSetting::PlaneStreaming { planes_per_cube } => {
            let lanes = hw.plane_dim()? as usize;
            if planes_per_cube == 0 || planes_per_cube * lanes > max_units {
                return Err(Decline::Unserved {
                    why: "planes_per_cube exceeds device max_units_per_cube",
                });
            }
            let mode = if setting.is_held() {
                let shape = ComposeHeldShape::fit_for_spec(
                    hw,
                    lines_per_row,
                    lanes,
                    lanes * planes_per_cube,
                    lane_count,
                    held_regs_per_elem,
                    acc_regs_per_lane,
                    spec,
                )
                .ok_or(Decline::Unserved {
                    why: "row exceeds HeldRow per-unit line or register budget",
                })?;
                ComposeMode::Held(shape)
            } else {
                if !ComposeHeldShape::fits_streaming_registers(
                    hw,
                    lanes * planes_per_cube,
                    lane_count,
                    acc_regs_per_lane,
                    spec,
                ) {
                    return Err(Decline::Unserved {
                        why: "coupled streaming accumulators exceed per-unit register budget",
                    });
                }
                ComposeMode::Streaming
            };
            let cubes = rows.div_ceil(planes_per_cube);
            let launch = LaunchSettings {
                cube_dim: CubeDim::new_2d(lanes as u32, planes_per_cube as u32),
                cube_count: cube_count_for(hw, cubes)?,
                vectors: (),
            }
            .validate(hw)?;
            Ok(ComposePrepared::new(
                make_bp(
                    ComposeBlueprintKind::Plane {
                        lanes,
                        planes_per_cube,
                    },
                    mode,
                ),
                launch,
                0,
            ))
        }
        ComposeSetting::CubeHeld { planes } | ComposeSetting::CubeStreaming { planes } => {
            let lanes = hw.plane_dim()? as usize;
            if planes == 0 || planes * lanes > max_units || planes.next_power_of_two() > lanes {
                return Err(Decline::Unserved {
                    why: "cube plane count exceeds device limits or plane-0 shuffle width",
                });
            }
            let shared_memory = cube_compose_shared_bytes_for_spec(
                planes,
                max_results,
                problem.accumulator.size(),
                max_indices,
                max_bcast,
            );
            if shared_memory > hw.shared_memory_budget() {
                return Err(Decline::Unserved {
                    why: "cube shared memory exceeds device budget",
                });
            }
            let mode = if setting.is_held() {
                let shape = ComposeHeldShape::fit_for_spec(
                    hw,
                    lines_per_row,
                    planes * lanes,
                    planes * lanes,
                    lane_count,
                    held_regs_per_elem,
                    acc_regs_per_lane,
                    spec,
                )
                .ok_or(Decline::Unserved {
                    why: "row exceeds HeldRow per-unit line or register budget",
                })?;
                ComposeMode::Held(shape)
            } else {
                if !ComposeHeldShape::fits_streaming_registers(
                    hw,
                    planes * lanes,
                    lane_count,
                    acc_regs_per_lane,
                    spec,
                ) {
                    return Err(Decline::Unserved {
                        why: "coupled streaming accumulators exceed per-unit register budget",
                    });
                }
                ComposeMode::Streaming
            };
            let launch = LaunchSettings {
                cube_dim: CubeDim::new_2d(lanes as u32, planes as u32),
                cube_count: cube_count_for(hw, rows)?,
                vectors: (),
            }
            .validate(hw)?;
            Ok(ComposePrepared::new(
                make_bp(ComposeBlueprintKind::Cube { lanes, planes }, mode),
                launch,
                shared_memory,
            ))
        }
    }
}

/// Analytical [`KernelEstimate`] for a prepared composed-reduction launch.
fn estimate_prepared(
    problem: &ComposeRoutineProblem,
    prepared: &ComposePrepared,
) -> KernelEstimate {
    let launch = prepared.launch();
    let cubes = match launch.cube_count {
        CubeCount::Static(x, y, z) => Some(x as u64 * y as u64 * z as u64),
        CubeCount::Dynamic(_) => None,
    };
    let blueprint = prepared.blueprint();
    let rows_per_cube = blueprint.rows_per_cube().min(problem.row_count()) as u64;
    let row_elems = problem.reduced_extent() as u64;
    let is_held = prepared.is_held();
    let read_bytes_per_elem = if is_held {
        problem.retention.held_read_bytes_per_elem
    } else {
        problem.retention.streaming_read_bytes_per_elem
    };
    let read_bytes = rows_per_cube * row_elems * read_bytes_per_elem as u64;
    let write_bytes = rows_per_cube * row_elems * problem.retention.write_bytes_per_elem as u64;
    let run_bytes = (blueprint.lane_count() * problem.storage_elem.size()).max(1);

    let acc_regs_per_lane =
        u32::try_from(problem.accumulator.size().div_ceil(4).max(1)).unwrap_or(u32::MAX);
    let extra_outer =
        u32::try_from(problem.spec.total_outer_live_words.saturating_sub(2)).unwrap_or(u32::MAX);
    let work = match blueprint.mode() {
        ComposeMode::Held(shape) => {
            let scalar_chains = if shape.lines_per_unit <= 3 {
                1u32
            } else if shape.lines_per_unit <= 7 {
                2u32
            } else {
                4u32
            };
            let mut uw = shape.unit_work_with_storage(
                blueprint.lane_count(),
                problem.live_bytes_per_elem(),
                problem.storage_elem.size(),
            );
            let extra = problem.spec.max_held_extra_acc_and_temp_regs(
                blueprint.lane_count(),
                scalar_chains,
                acc_regs_per_lane,
                shape.lines_per_unit,
            );
            uw.registers = uw
                .registers
                .saturating_add(extra)
                .saturating_add(extra_outer);
            uw
        }
        ComposeMode::Streaming => UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: problem
                .spec
                .max_streaming_acc_and_temp_regs(blueprint.lane_count(), acc_regs_per_lane)
                .saturating_add(extra_outer)
                .max(4),
        },
    };
    let stages = (problem
        .lines_per_row(blueprint.lane_count())
        .div_ceil(blueprint.units_per_row())
        * problem.spec.barrier_count().max(1)) as u64;
    let shared_bytes = (prepared.shared_memory() * problem.spec.barrier_count().max(1)) as u64;
    let ops_per_elem = (problem.spec.barrier_count()
        + usize::from(problem.spec.has_final_element_stage)
        + if is_held {
            0
        } else {
            problem.retention.streaming_recompute_ops_per_elem
        })
    .max(1) as u64;

    KernelEstimate {
        cubes,
        cube: CubeFootprint {
            units: launch.units_per_cube(),
            shared_memory: prepared.shared_memory(),
        },
        demand: Some(problem.demand()),
        staging: Some(CubeStaging {
            operations: (rows_per_cube * row_elems * ops_per_elem) as f64,
            reads: vec![GlobalStream::new(read_bytes, run_bytes)],
            writes: vec![GlobalStream::new(write_bytes, run_bytes)],
            stages,
            slot_count: 1,
            drain_atomics: 0,
            shared_reads: shared_bytes,
            shared_writes: shared_bytes,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
        }),
        work: Some(work),
    }
}
