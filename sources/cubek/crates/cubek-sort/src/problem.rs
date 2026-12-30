use cubecl::{CubeCount, CubeDim};
use cubek_std::Hardware;
use thiserror::Error;

/// Maximum padded power-of-two sort extent supported by persistent `cubek-sort`.
pub const MAX_SORT_EXTENT: usize = 16_384;

/// Errors raised when validating a [`SortProblem`] or selecting a [`SortBlueprint`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SortError {
    #[error("sort value byte width {0} outside supported range 1..=8")]
    UnsupportedValueBytes(usize),
    #[error("sort index byte width {0} outside supported range 1..=8")]
    UnsupportedIndexBytes(usize),
    #[error("sort extent {sort_extent} (padded {padded}) exceeds maximum {MAX_SORT_EXTENT}")]
    ExtentExceeded { sort_extent: usize, padded: usize },
    #[error("device does not report an exact power-of-two hardware plane width: {0}")]
    UnsupportedPlaneDim(String),
    #[error("required shared memory {required} bytes exceeds device budget {budget} bytes")]
    SharedMemoryExceeded { required: usize, budget: usize },
    #[error("launch grid exceeds device max_cube_count: {0}")]
    GridExceeded(String),
}

/// Logical persistent sort problem geometry independent of physical GPU scheduling.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SortProblem {
    /// Number of independent outer rows to sort.
    pub outer_numel: usize,
    /// Logical extent `R` along the sort dimension.
    pub sort_extent: usize,
    /// Storage byte width of each value element (`1..=8`).
    pub value_bytes: usize,
    /// Storage byte width of each index element (`1..=8`).
    pub index_bytes: usize,
    /// Whether ties preserve original ascending index order.
    pub stable: bool,
    /// Whether values are sorted in descending order.
    pub descending: bool,
}

impl SortProblem {
    /// Number of `u32` words needed to hold one raw value bit pattern (`1` or `2`).
    pub fn value_u32_words(&self) -> usize {
        self.value_bytes.div_ceil(4)
    }

    /// Number of `u32` words needed to hold one raw index bit pattern (`1` or `2`).
    pub fn index_u32_words(&self) -> usize {
        self.index_bytes.div_ceil(4)
    }

    /// Padded power-of-two sort length `P >= sort_extent`.
    pub fn padded_extent(&self) -> usize {
        if self.sort_extent <= 1 {
            1
        } else {
            self.sort_extent.next_power_of_two()
        }
    }

    /// Validates problem invariants.
    pub fn validate(&self) -> Result<(), SortError> {
        if self.value_bytes == 0 || self.value_bytes > 8 {
            return Err(SortError::UnsupportedValueBytes(self.value_bytes));
        }
        if self.index_bytes == 0 || self.index_bytes > 8 {
            return Err(SortError::UnsupportedIndexBytes(self.index_bytes));
        }
        if self.sort_extent > MAX_SORT_EXTENT {
            return Err(SortError::ExtentExceeded {
                sort_extent: self.sort_extent,
                padded: self
                    .sort_extent
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX),
            });
        }
        let padded = self.padded_extent();
        if padded > MAX_SORT_EXTENT {
            return Err(SortError::ExtentExceeded {
                sort_extent: self.sort_extent,
                padded,
            });
        }
        Ok(())
    }
}

/// Deterministic physical blueprint chosen by [`select_blueprint`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SortBlueprint {
    /// Hardware plane width `W` (power of two, e.g. 32 on NVIDIA, 32/64 on AMD).
    pub plane_dim: u32,
    /// Padded power-of-two extent `P` (`1` or `2^n_dims`).
    pub padded_extent: usize,
    /// `log2(padded_extent)` (0 when `padded_extent == 1`).
    pub n_dims: usize,
    /// Threads per cube (`cube_dim.x`), power of two and multiple of `plane_dim`.
    pub cube_dim_x: u32,
    /// Contiguous elements owned per thread (`E`), power of two (`>= 1`).
    pub items_per_thread: usize,
    /// Number of `u32` words per value (`1` or `2`).
    pub value_u32_words: usize,
    /// Number of `u32` words per index (`1` or `2`).
    pub index_u32_words: usize,
    /// Whether any cross-plane shared-memory exchange stage is needed (`P > E * W`).
    pub needs_shared_memory: bool,
    /// Shared memory bytes required per cube.
    pub shared_memory_bytes: usize,
}

impl SortBlueprint {
    /// Cube dim for the persistent bitonic sort kernel.
    pub fn cube_dim(&self) -> CubeDim {
        CubeDim::new_1d(self.cube_dim_x)
    }

    /// Cube count for the persistent bitonic sort kernel (one cube per outer row).
    pub fn cube_count(&self, problem: &SortProblem) -> Result<CubeCount, SortError> {
        let outer = u32::try_from(problem.outer_numel)
            .map_err(|_| SortError::GridExceeded(format!("outer_numel={}", problem.outer_numel)))?;
        Ok(CubeCount::Static(outer.max(1), 1, 1))
    }
}

fn highest_pow2_le(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    1usize << (usize::BITS - 1 - n.leading_zeros())
}

/// Deterministically selects a [`SortBlueprint`] for `(hw, problem)` with zero autotuning.
pub fn select_blueprint(hw: &Hardware, problem: &SortProblem) -> Result<SortBlueprint, SortError> {
    problem.validate()?;
    let plane_dim = hw
        .plane_dim()
        .map_err(|d| SortError::UnsupportedPlaneDim(format!("{d}")))?;
    if !plane_dim.is_power_of_two() || plane_dim == 0 {
        return Err(SortError::UnsupportedPlaneDim(format!("{plane_dim}")));
    }
    let w = plane_dim as usize;
    let max_units_pow2 = highest_pow2_le(hw.properties.hardware.max_units_per_cube as usize);
    if max_units_pow2 < w {
        return Err(SortError::UnsupportedPlaneDim(format!(
            "plane_dim={plane_dim} > max_units={}",
            hw.properties.hardware.max_units_per_cube
        )));
    }

    let padded = problem.padded_extent();
    let n_dims = if padded <= 1 {
        0
    } else {
        padded.trailing_zeros() as usize
    };
    let value_u32_words = problem.value_u32_words();
    let index_u32_words = problem.index_u32_words();

    let (cube_dim_x, items_per_thread) = if padded <= w {
        // Single plane, E = 1: active lanes 0..P, zero shared memory, zero barriers.
        (plane_dim, 1usize)
    } else if padded <= 4 * w {
        // Single plane, E = 2 or 4: register-local + ShuffleXorOp, zero smem, zero barriers.
        (plane_dim, padded / w)
    } else {
        // Multi-plane: target E = 4 up to cube_dim = 512 (capped by max_units_pow2),
        // growing E as power of two for larger P (e.g. P=4096 -> 512x8).
        let cap_threads = 512usize.min(max_units_pow2).max(w);
        let desired_threads = (padded / 4).clamp(w, cap_threads);
        let threads = highest_pow2_le(desired_threads).max(w);
        let e = (padded / threads).max(1);
        (threads as u32, e)
    };

    let needs_shared_memory = padded > items_per_thread * w;
    let shared_memory_bytes = if needs_shared_memory {
        // val_smem (u32) + idx_smem (u32) + valid_smem (u8 aligned to 4B)
        let val_bytes = padded
            .checked_mul(value_u32_words)
            .and_then(|v| v.checked_mul(4))
            .ok_or(SortError::SharedMemoryExceeded {
                required: usize::MAX,
                budget: hw.shared_memory_budget(),
            })?;
        let idx_bytes = padded
            .checked_mul(index_u32_words)
            .and_then(|v| v.checked_mul(4))
            .ok_or(SortError::SharedMemoryExceeded {
                required: usize::MAX,
                budget: hw.shared_memory_budget(),
            })?;
        let valid_bytes = padded.next_multiple_of(4);
        val_bytes
            .checked_add(idx_bytes)
            .and_then(|v| v.checked_add(valid_bytes))
            .ok_or(SortError::SharedMemoryExceeded {
                required: usize::MAX,
                budget: hw.shared_memory_budget(),
            })?
    } else {
        0
    };

    let budget = hw.shared_memory_budget();
    if shared_memory_bytes > budget {
        return Err(SortError::SharedMemoryExceeded {
            required: shared_memory_bytes,
            budget,
        });
    }

    let bp = SortBlueprint {
        plane_dim,
        padded_extent: padded,
        n_dims,
        cube_dim_x,
        items_per_thread,
        value_u32_words,
        index_u32_words,
        needs_shared_memory,
        shared_memory_bytes,
    };

    let max_grid = hw.properties.hardware.max_cube_count;
    if let CubeCount::Static(gx, gy, gz) = bp.cube_count(problem)?
        && (gx > max_grid.0 || gy > max_grid.1 || gz > max_grid.2)
    {
        return Err(SortError::GridExceeded(format!(
            "grid ({gx}, {gy}, {gz}) exceeds max {:?}",
            max_grid
        )));
    }
    Ok(bp)
}
