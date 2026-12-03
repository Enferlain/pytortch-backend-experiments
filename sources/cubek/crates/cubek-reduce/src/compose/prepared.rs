//! Prepared launch and compilation-deduplication blueprint for composed reductions.

use cubecl::ir::ElemType;
use cubek_microkernel::compose::{ComposeHeldShape, GroupReduce};
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::routine::LaunchSettings;

/// Physical retention mode of a prepared composed-reduction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComposeMode {
    /// Cross-stage live values retained in per-unit registers between Pass 1 and Pass 2.
    Held(ComposeHeldShape),
    /// Pass 2 reloads/recomputes Stage-0 values from memory with zero held register storage.
    Streaming,
}

impl ComposeMode {
    /// Whether this prepared launch retains cross-stage values in registers.
    pub fn is_held(self) -> bool {
        matches!(self, Self::Held(_))
    }
}

/// Ownership-topology specialization of a [`ComposeBlueprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComposeBlueprintKind {
    Unit {
        units_per_cube: usize,
    },
    CubeGroups {
        units: usize,
        groups: usize,
        group_reduce: GroupReduce,
    },
    Plane {
        lanes: usize,
        planes_per_cube: usize,
    },
    Cube {
        lanes: usize,
        planes: usize,
    },
}

/// Compilation-identity blueprint of a prepared composed-reduction routine.
///
/// Two candidates compile identical device code exactly when their [`ComposeBlueprint`]s are
/// equal (cube count is a runtime grid parameter and excluded from compilation equality).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComposeBlueprint {
    pub kind: ComposeBlueprintKind,
    pub lane_count: usize,
    pub mode: ComposeMode,
    pub operation: ReduceOperation,
    pub accumulator: ElemType,
    pub outer_live_words: usize,
}

impl ComposeBlueprint {
    /// Vector line width (`N`) bound for this launch.
    pub fn lane_count(&self) -> usize {
        self.lane_count
    }

    /// Physical retention mode (`Held` vs `Streaming`).
    pub fn mode(&self) -> ComposeMode {
        self.mode
    }

    /// Units cooperatively owning one row.
    pub fn units_per_row(&self) -> usize {
        match self.kind {
            ComposeBlueprintKind::Unit { .. } => 1,
            ComposeBlueprintKind::CubeGroups { units, .. } => units,
            ComposeBlueprintKind::Plane { lanes, .. } => lanes,
            ComposeBlueprintKind::Cube { lanes, planes } => lanes * planes,
        }
    }

    /// Rows owned per cube.
    pub fn rows_per_cube(&self) -> usize {
        match self.kind {
            ComposeBlueprintKind::Unit { units_per_cube } => units_per_cube,
            ComposeBlueprintKind::CubeGroups { groups, .. } => groups,
            ComposeBlueprintKind::Plane {
                planes_per_cube, ..
            } => planes_per_cube,
            ComposeBlueprintKind::Cube { .. } => 1,
        }
    }
}

/// Prepared launch of a [`ComposeCandidate`](crate::compose::ComposeCandidate): its compilation
/// blueprint, launch geometry (`CubeCount` / `CubeDim`), and dynamic shared-memory footprint.
#[derive(Debug, Clone)]
pub struct ComposePrepared {
    blueprint: ComposeBlueprint,
    launch: LaunchSettings,
    shared_memory: usize,
}

impl ComposePrepared {
    pub(crate) fn new(
        blueprint: ComposeBlueprint,
        launch: LaunchSettings,
        shared_memory: usize,
    ) -> Self {
        Self {
            blueprint,
            launch,
            shared_memory,
        }
    }

    /// Launch geometry (`cube_dim`, `cube_count`).
    pub fn launch(&self) -> &LaunchSettings {
        &self.launch
    }

    /// Compilation blueprint.
    pub fn blueprint(&self) -> &ComposeBlueprint {
        &self.blueprint
    }

    /// Vector line width (`N`) chosen for this launch.
    pub fn lane_count(&self) -> usize {
        self.blueprint.lane_count()
    }

    /// Whether this prepared launch retains live values in `HeldRow` registers.
    pub fn is_held(&self) -> bool {
        self.blueprint.mode().is_held()
    }

    /// Shared memory bytes used per cube.
    pub fn shared_memory(&self) -> usize {
        self.shared_memory
    }
}

/// Two prepared launches belong to the same `prepared_group` (compile identical kernels) exactly
/// when their blueprints match.
impl PartialEq for ComposePrepared {
    fn eq(&self, other: &Self) -> bool {
        self.blueprint == other.blueprint
    }
}

impl Eq for ComposePrepared {}
