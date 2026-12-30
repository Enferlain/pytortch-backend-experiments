use cubecl::{
    CubeCount, CubeDim,
    features::AtomicUsage,
    ir::{ElemType, Type, UIntKind},
};
use cubek_std::Hardware;
use thiserror::Error;

/// Maximum tuple arity supported by `cubek-scan`.
pub const MAX_SCAN_TUPLE_ARITY: usize = 4;

/// Maximum packed 32-bit words per tuple item (`4 * 8 bytes = 8 u32 words`).
pub const MAX_ITEM_U32_WORDS: usize = 8;

/// Errors raised when validating a [`ScanProblem`] or selecting a [`ScanBlueprint`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScanError {
    #[error("scan tuple arity {0} outside supported range 1..={MAX_SCAN_TUPLE_ARITY}")]
    UnsupportedArity(usize),
    #[error("scan component byte width {0} outside supported range 1..=8")]
    UnsupportedComponentBytes(usize),
    #[error("split scan requires tuple arity 1, got {0}")]
    SplitRequiresUnaryTuple(usize),
    #[error("device does not report an exact hardware plane width: {0}")]
    UnsupportedPlaneDim(String),
    #[error("required shared memory {required} bytes exceeds device budget {budget} bytes")]
    SharedMemoryExceeded { required: usize, budget: usize },
    #[error("launch grid exceeds device max_cube_count: {0}")]
    GridExceeded(String),
    #[error("incompatible scan blueprint: {0}")]
    InvalidBlueprint(String),
    #[error("scan workspace too small: provided {provided} u64 words, required {required}")]
    WorkspaceTooSmall { provided: usize, required: usize },
}

/// Execution strategy selected for a [`ScanProblem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScanMode {
    /// One cube per outer row; loops across tiles with exact 4-level carry.
    SingleCube,
    /// Single-pass decoupled lookback with dynamic logical tile IDs (CUDA sm_70+ / HIP).
    SplitDecoupledLookback,
    /// Deadlock-free 3-pass fallback for targets without decoupled-lookback guarantees.
    MultiPass,
}

/// Workspace descriptor wire format for [`ScanMode::SplitDecoupledLookback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StatusFormat {
    /// Single `Atomic<u64>` per tile packing `(payload_u32 << 32) | flag_u32`.
    Packed32,
    /// Three `Atomic<u64>` words per tile `[flag, aggregate_bits, inclusive_bits]`
    /// synchronized with device-scoped release/acquire on `flag`.
    Split64,
}

/// Logical scan problem geometry independent of physical GPU scheduling.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScanProblem {
    /// Number of independent outer rows to scan.
    pub outer_numel: usize,
    /// Extent `R` along the scan dimension.
    pub scan_extent: usize,
    /// Byte size per element for each component in the `K in 1..=4` scan tuple.
    pub component_bytes: Vec<usize>,
    /// Whether the caller requests multi-block split execution (`ir.SplitScan`).
    pub split_requested: bool,
}

impl ScanProblem {
    /// Tuple arity `K`.
    pub fn arity(&self) -> usize {
        self.component_bytes.len()
    }

    /// Number of `u32` words needed to pack one heterogeneous tuple item in shared memory.
    pub fn item_u32_words(&self) -> usize {
        self.component_bytes.iter().map(|&b| b.div_ceil(4)).sum()
    }

    /// Validates problem invariants.
    pub fn validate(&self) -> Result<(), ScanError> {
        let k = self.arity();
        if k == 0 || k > MAX_SCAN_TUPLE_ARITY {
            return Err(ScanError::UnsupportedArity(k));
        }
        for &b in &self.component_bytes {
            if b == 0 || b > 8 {
                return Err(ScanError::UnsupportedComponentBytes(b));
            }
        }
        if self.split_requested && k != 1 {
            return Err(ScanError::SplitRequiresUnaryTuple(k));
        }
        Ok(())
    }
}

/// Deterministic physical blueprint chosen by [`select_blueprint`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScanBlueprint {
    pub mode: ScanMode,
    /// Hardware plane width `W` (e.g., 32 on NVIDIA, 32/64 on AMD).
    pub plane_dim: u32,
    /// Threads per cube (`cube_dim.x`), always a multiple of `plane_dim` and `<= plane_dim * plane_dim`.
    pub cube_dim_x: u32,
    /// Contiguous elements owned per thread per tile (`E`).
    pub items_per_thread: usize,
    /// Number of `u32` words used per tuple item in shared memory.
    pub item_u32_words: usize,
    /// Number of tiles along the scan dimension (`div_ceil(scan_extent, tile_size)`).
    pub num_tiles: usize,
    /// Status word format when `mode == ScanMode::SplitDecoupledLookback`.
    pub status_format: Option<StatusFormat>,
    /// Shared memory bytes required per cube.
    pub shared_memory_bytes: usize,
}

impl ScanBlueprint {
    /// Logical elements processed per tile (`cube_dim_x * items_per_thread`).
    pub fn tile_size(&self) -> usize {
        self.cube_dim_x as usize * self.items_per_thread
    }

    /// Number of planes per cube (`cube_dim_x / plane_dim`).
    pub fn num_planes(&self) -> usize {
        (self.cube_dim_x / self.plane_dim) as usize
    }

    /// Number of `u64` workspace elements required (zero for `SingleCube`).
    pub fn workspace_u64_words(&self, problem: &ScanProblem) -> Result<usize, ScanError> {
        if problem.outer_numel == 0 || problem.scan_extent == 0 {
            return Ok(0);
        }
        match self.mode {
            ScanMode::SingleCube => Ok(0),
            ScanMode::SplitDecoupledLookback => {
                let words_per_tile = match self.status_format {
                    Some(StatusFormat::Packed32) => 1usize,
                    Some(StatusFormat::Split64) => 3usize,
                    None => 0usize,
                };
                // Layout: [outer_numel dynamic tile counters] ++ [outer_numel * num_tiles * words_per_tile]
                let status_words = problem
                    .outer_numel
                    .checked_mul(self.num_tiles)
                    .and_then(|v| v.checked_mul(words_per_tile))
                    .ok_or_else(|| {
                        ScanError::GridExceeded("scan workspace size overflow".into())
                    })?;
                problem
                    .outer_numel
                    .checked_add(status_words)
                    .ok_or_else(|| ScanError::GridExceeded("scan workspace size overflow".into()))
            }
            ScanMode::MultiPass => problem
                .outer_numel
                .checked_mul(self.num_tiles)
                .ok_or_else(|| ScanError::GridExceeded("scan partials size overflow".into())),
        }
    }

    /// Cube dim for the primary scan kernel.
    pub fn cube_dim(&self) -> CubeDim {
        CubeDim::new_1d(self.cube_dim_x)
    }

    /// Cube count for the primary scan kernel.
    pub fn cube_count(&self, problem: &ScanProblem) -> Result<CubeCount, ScanError> {
        let outer = u32::try_from(problem.outer_numel)
            .map_err(|_| ScanError::GridExceeded(format!("outer_numel={}", problem.outer_numel)))?;
        match self.mode {
            ScanMode::SingleCube => Ok(CubeCount::Static(outer.max(1), 1, 1)),
            ScanMode::SplitDecoupledLookback | ScanMode::MultiPass => {
                let tiles = u32::try_from(self.num_tiles).map_err(|_| {
                    ScanError::GridExceeded(format!("num_tiles={}", self.num_tiles))
                })?;
                Ok(CubeCount::Static(tiles.max(1), outer.max(1), 1))
            }
        }
    }
}

/// Returns whether `hw` guarantees device-scoped 64-bit atomics and resident CTA
/// forward progress required for [`ScanMode::SplitDecoupledLookback`].
pub fn supports_decoupled_lookback(hw: &Hardware) -> bool {
    if hw.plane_dim().is_err() {
        return false;
    }
    if hw.properties.hardware.num_cpu_cores.is_some() {
        return false;
    }
    if !hw.properties.features.device_acquire_release_atomics {
        return false;
    }
    let u64_atomic = Type::atomic(ElemType::UInt(UIntKind::U64));
    hw.properties
        .atomic_type_usage(u64_atomic)
        .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
}

/// Deterministically selects a [`ScanBlueprint`] for `(hw, problem)` with zero autotuning.
pub fn select_blueprint(hw: &Hardware, problem: &ScanProblem) -> Result<ScanBlueprint, ScanError> {
    problem.validate()?;
    let plane_dim = hw
        .plane_dim()
        .map_err(|d| ScanError::UnsupportedPlaneDim(format!("{d}")))?;
    let max_units = hw
        .properties
        .hardware
        .max_units_per_cube
        .min(plane_dim.saturating_mul(plane_dim));
    let item_u32_words = problem.item_u32_words();

    let (mode, cube_dim_x, mut items_per_thread, status_format) = if problem.split_requested {
        let threads = 512u32.min(max_units).max(plane_dim);
        let threads = (threads / plane_dim) * plane_dim;
        let e = 4usize;
        let tile = threads as usize * e;
        if problem.scan_extent <= tile {
            (ScanMode::SingleCube, threads, e, None)
        } else if supports_decoupled_lookback(hw) {
            let fmt = if problem.component_bytes[0] <= 4 {
                StatusFormat::Packed32
            } else {
                StatusFormat::Split64
            };
            (ScanMode::SplitDecoupledLookback, threads, e, Some(fmt))
        } else {
            (ScanMode::MultiPass, threads, e, None)
        }
    } else {
        let (threads, e) = if problem.scan_extent <= plane_dim as usize {
            (plane_dim, 1usize)
        } else if problem.scan_extent <= 128.min(max_units as usize) {
            let planes = problem.scan_extent.div_ceil(plane_dim as usize) as u32;
            ((planes * plane_dim).min(max_units), 1usize)
        } else if problem.scan_extent <= 256 {
            let threads = 64u32.min(max_units).max(plane_dim);
            ((threads / plane_dim) * plane_dim, 4usize)
        } else if problem.scan_extent <= 1024 {
            let threads = 128u32.min(max_units).max(plane_dim);
            ((threads / plane_dim) * plane_dim, 4usize)
        } else {
            let threads = 256u32.min(max_units).max(plane_dim);
            ((threads / plane_dim) * plane_dim, 4usize)
        };
        (ScanMode::SingleCube, threads, e, None)
    };

    let num_planes = (cube_dim_x / plane_dim) as usize;
    let slot_words = item_u32_words;
    let budget = hw.shared_memory_budget();
    // Shrink items_per_thread if coalesced transpose scratch + prefix smem exceeds budget.
    let shared_memory_bytes = loop {
        let tile_size = cube_dim_x as usize * items_per_thread;
        let transpose_u32 = if items_per_thread > 1 {
            (tile_size + (tile_size >> 5) + 1) * item_u32_words
        } else {
            0
        };
        let smem_u32 = (num_planes * 2 + 2) * slot_words + 4 + transpose_u32;
        let bytes = smem_u32 * 4;
        if bytes <= budget || items_per_thread <= 1 {
            break bytes;
        }
        items_per_thread /= 2;
    };
    if shared_memory_bytes > budget {
        return Err(ScanError::SharedMemoryExceeded {
            required: shared_memory_bytes,
            budget,
        });
    }

    let tile_size = cube_dim_x as usize * items_per_thread;
    let num_tiles = if problem.scan_extent == 0 {
        0
    } else {
        problem.scan_extent.div_ceil(tile_size)
    };

    let bp = ScanBlueprint {
        mode,
        plane_dim,
        cube_dim_x,
        items_per_thread,
        item_u32_words,
        num_tiles,
        status_format,
        shared_memory_bytes,
    };
    // Validate cube counts against device limits.
    let max_grid = hw.properties.hardware.max_cube_count;
    if let CubeCount::Static(gx, gy, gz) = bp.cube_count(problem)?
        && (gx > max_grid.0 || gy > max_grid.1 || gz > max_grid.2)
    {
        return Err(ScanError::GridExceeded(format!(
            "grid ({gx}, {gy}, {gz}) exceeds max {:?}",
            max_grid
        )));
    }
    Ok(bp)
}
