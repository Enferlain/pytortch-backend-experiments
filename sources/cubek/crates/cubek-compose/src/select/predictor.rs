//! Execution-time predictor ([`TimePredictor`]) and architecture-neutral SM occupancy/spilling
//! analyzer ([`OccupancyAnalysis`]) converting a [`KernelEstimate`], [`HardwareProperties`], and
//! device peak rates into a [`PredictedTime`].

use cubecl::ir::HardwareProperties;
use cubecl::tile::launch::MoveFill;
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, CubeStaging, KernelEstimate, PredictedTime};

use super::coefficients::{CostModelCoefficients, HardwareRates};

const NANOS_PER_SECOND: f64 = 1.0e9;

/// Architecture-neutral resource, register-spilling, occupancy, and wave-utilization summary for
/// one physically legal candidate on a target device.
///
/// Physical legality (whether a cube fits `max_units_per_cube` and `max_shared_memory_size`) is
/// checked during structural preparation before prediction. This struct separates performance
/// effects — register spilling, resident cubes per SM, active unit occupancy, and SM wave
/// quantization — from legality so spilling candidates are demoted rather than declared illegal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OccupancyAnalysis {
    /// Number of planes/warps in one cube.
    pub planes_per_cube: u32,
    /// 32-bit registers allocated per plane/warp after applying `register_alloc_granularity`.
    pub registers_per_plane: u32,
    /// Total 32-bit registers required by one cube before spilling.
    pub registers_per_cube: u32,
    /// Estimated 32-bit registers spilled per unit when per-unit or per-cube/SM register limits
    /// are exceeded (`0` when the cube fits without spilling).
    pub spilled_registers_per_unit: u32,
    /// Maximum cubes resident concurrently on one SM/compute unit (`>= 1` for a legal cube).
    pub resident_cubes_per_sm: u32,
    /// Active unit occupancy fraction on one SM in `(0.0, 1.0]`, or `1.0` when `max_units_per_sm`
    /// is not reported.
    pub unit_occupancy: f64,
    /// Number of streaming multiprocessors / compute units reported by `hw` (if any).
    pub sm_count: Option<u32>,
    /// Total full-or-partial chip waves `ceil(cubes / (sm_count * resident_cubes_per_sm))` (`1`
    /// when SM count is not reported).
    pub waves: u64,
    /// Wave-quantization / SM load-imbalance multiplier `>= 1.0`: ratio of the busiest SM's cube
    /// count `ceil(cubes / sm_count)` to the ideal average `cubes / sm_count`.
    pub wave_utilization_penalty: f64,
    /// Effective SM execution efficiency in `(0.0, 1.0]` reflecting warp-scheduler / sub-core
    /// saturation and latency hiding from resident planes per SM.
    pub sm_efficiency: f64,
}

/// Predicts kernel execution time from [`KernelEstimate`] counts, device [`HardwareProperties`],
/// and reported peak throughput rates.
#[derive(Debug, Clone, Copy)]
pub struct TimePredictor {
    coefficients: CostModelCoefficients,
}

impl TimePredictor {
    /// Creates a predictor using `coefficients`.
    pub const fn new(coefficients: CostModelCoefficients) -> Self {
        Self { coefficients }
    }

    /// Analyzes SM register allocation, spilling, shared-memory/block/thread residency, and wave
    /// utilization for `estimate` on `hw`.
    ///
    /// Returns `None` if `estimate` omits `cubes` or `work`. Never rejects spilling candidates:
    /// spilling is reported via `spilled_registers_per_unit > 0` with `resident_cubes_per_sm = 1`.
    pub fn analyze_occupancy(
        hw: &HardwareProperties,
        estimate: &KernelEstimate,
    ) -> Option<OccupancyAnalysis> {
        let cubes = estimate.cubes?;
        let work = estimate.work.as_ref()?;
        let units = estimate.cube.units.max(1);
        let plane_size = hw.plane_size_max.max(1);
        let planes_per_cube = units.div_ceil(plane_size).max(1);

        let raw_plane_regs = work.registers.saturating_mul(plane_size);
        let registers_per_plane = match hw.register_alloc_granularity {
            Some(granularity) if granularity > 0 => raw_plane_regs.next_multiple_of(granularity),
            _ => raw_plane_regs,
        };
        let registers_per_cube = registers_per_plane.saturating_mul(planes_per_cube);

        let unit_excess = hw
            .max_unit_register_count
            .map_or(0, |cap| work.registers.saturating_sub(cap));
        let cube_reg_cap = match (hw.max_registers_per_cube, hw.max_registers_per_sm) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let cube_excess = cube_reg_cap.map_or(0, |cap| {
            registers_per_cube.saturating_sub(cap).div_ceil(units)
        });
        let spilled_registers_per_unit = unit_excess.max(cube_excess);

        let mut resident = hw.max_cubes_per_sm.unwrap_or(u32::MAX);
        if let Some(max_units_sm) = hw.max_units_per_sm {
            resident = resident.min(max_units_sm / units);
        }
        if let Some(max_regs_sm) = hw.max_registers_per_sm
            && registers_per_cube > 0
        {
            resident = resident.min(max_regs_sm / registers_per_cube);
        }
        if let Some(max_smem_sm) = hw.max_shared_memory_per_sm
            && estimate.cube.shared_memory > 0
        {
            let by_smem = (max_smem_sm / estimate.cube.shared_memory).min(u32::MAX as usize) as u32;
            resident = resident.min(by_smem);
        }
        let resident_cubes_per_sm = resident.max(1);

        let unit_occupancy = match hw.max_units_per_sm {
            Some(max_units_sm) if max_units_sm > 0 => {
                let active_units = resident_cubes_per_sm
                    .saturating_mul(units)
                    .min(max_units_sm);
                (active_units as f64 / max_units_sm as f64).clamp(1.0e-3, 1.0)
            }
            _ => 1.0,
        };

        let is_gpu = hw.num_cpu_cores.is_none();
        let (waves, wave_utilization_penalty, sm_efficiency) = match (
            is_gpu,
            hw.num_streaming_multiprocessors.filter(|&sm| sm > 0),
        ) {
            (true, Some(sm_count)) if cubes > 0 => {
                let sm_u64 = sm_count as u64;
                let cubes_per_wave = sm_u64.saturating_mul(resident_cubes_per_sm as u64).max(1);
                let waves = cubes.div_ceil(cubes_per_wave);
                let max_cubes_per_sm = cubes.div_ceil(sm_u64);
                let wave_penalty = (max_cubes_per_sm as f64 * sm_u64 as f64) / (cubes as f64);

                // Effective resident planes on active SMs: capped by actual cubes per SM when the
                // grid does not fill every resident slot.
                let active_cubes_per_sm =
                    (cubes as f64 / sm_u64 as f64).clamp(1.0, resident_cubes_per_sm as f64);
                let active_planes = active_cubes_per_sm * planes_per_cube as f64;
                // Sub-core / warp-scheduler saturation derived from device properties: each
                // partition needs at least one active plane to issue instructions, and two planes
                // per partition to hide pipeline/memory latency. Uses `num_tensor_cores` as the
                // reported SM sub-core count when available, falling back to 4 (the standard
                // four-partition SM layout) where unreported (e.g., HIP/Metal/LLVM).
                let subcores = hw.num_tensor_cores.unwrap_or(4).max(1) as f64;
                let subcore_sat = (active_planes / subcores).min(1.0);
                let latency_hiding = 0.85 + 0.15 * (active_planes / (2.0 * subcores)).min(1.0);
                let sm_eff = (subcore_sat * latency_hiding).clamp(0.1, 1.0);
                (waves, wave_penalty.max(1.0), sm_eff)
            }
            _ => (1, 1.0, 1.0),
        };

        Some(OccupancyAnalysis {
            planes_per_cube,
            registers_per_plane,
            registers_per_cube,
            spilled_registers_per_unit,
            resident_cubes_per_sm,
            unit_occupancy,
            sm_count: hw.num_streaming_multiprocessors.filter(|&sm| sm > 0),
            waves,
            wave_utilization_penalty,
            sm_efficiency,
        })
    }

    /// Predicts execution time on `hw`, returning `None` when `estimate` is incomplete or `hw`
    /// omits any required peak throughput rate.
    pub fn predict(&self, hw: &Hardware, estimate: &KernelEstimate) -> Option<PredictedTime> {
        let rates = HardwareRates::from_hardware(hw);
        self.predict_with_properties(&hw.properties.hardware, estimate, &rates)
    }

    /// Predicts execution time on `hw` using explicit throughput `rates`, applying full SM
    /// resource, spilling, occupancy, and wave-utilization modeling from `hw.properties.hardware`.
    pub fn predict_with_hardware_and_rates(
        &self,
        hw: &Hardware,
        estimate: &KernelEstimate,
        rates: &HardwareRates,
    ) -> Option<PredictedTime> {
        self.predict_with_properties(&hw.properties.hardware, estimate, rates)
    }

    /// Predicts execution time using explicit [`HardwareProperties`] and [`HardwareRates`].
    pub fn predict_with_properties(
        &self,
        hw: &HardwareProperties,
        estimate: &KernelEstimate,
        rates: &HardwareRates,
    ) -> Option<PredictedTime> {
        let occupancy = Self::analyze_occupancy(hw, estimate)?;
        self.predict_core(estimate, rates, Some(occupancy))
    }

    /// Predicts execution time using explicit `rates` without SM hardware topology properties,
    /// returning `None` when `estimate` is incomplete or any required rate is absent, non-finite,
    /// or non-positive. Packed dot products are timed as vector arithmetic where their own rate is
    /// none of the reported ones.
    pub fn predict_with_rates(
        &self,
        estimate: &KernelEstimate,
        rates: &HardwareRates,
    ) -> Option<PredictedTime> {
        self.predict_core(estimate, rates, None)
    }

    /// Selects up to `budget` candidate indices in ascending predicted-time order while preserving
    /// structural diversity across distinct `(cubes, units, registers, pipelining_stages,
    /// is_split)` execution families.
    ///
    /// Pass 1 takes the lowest-predicted-time candidate from each distinct structural family so
    /// tied layout/swizzle/strip variants of a single tile shape cannot crowd out alternative tile
    /// shapes or pipelining depths. Pass 2 fills any remaining slots by raw predicted time.
    pub fn shortlist_indices<'a>(
        ranked: &[(usize, f64, &'a KernelEstimate)],
        budget: usize,
    ) -> Vec<usize> {
        if budget == 0 || ranked.is_empty() {
            return Vec::new();
        }
        let mut sorted: Vec<(usize, f64, &'a KernelEstimate)> = ranked.to_vec();
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut picked = Vec::with_capacity(budget.min(sorted.len()));
        let mut seen_families = std::collections::HashSet::new();
        let mut deferred = Vec::new();

        for &(idx, _time, est) in &sorted {
            if picked.len() == budget {
                break;
            }
            let is_split = est.staging.as_ref().is_some_and(|s| s.drain_atomics > 0);
            let aspect_bytes = if is_split {
                0
            } else {
                est.staging
                    .as_ref()
                    .and_then(|s| s.reads.first())
                    .map_or(0, |r| r.bytes)
            };
            let family = (
                if is_split { 0 } else { est.cubes.unwrap_or(0) },
                aspect_bytes,
                est.cube.units,
                est.work.as_ref().map_or(0, |w| w.registers),
                est.staging
                    .as_ref()
                    .map_or(0usize, |s| s.pipelining.stage_count()),
                is_split,
            );
            if seen_families.insert(family) {
                picked.push(idx);
            } else {
                deferred.push(idx);
            }
        }
        for idx in deferred {
            if picked.len() == budget {
                break;
            }
            picked.push(idx);
        }
        picked
    }

    fn predict_core(
        &self,
        estimate: &KernelEstimate,
        rates: &HardwareRates,
        occupancy: Option<OccupancyAnalysis>,
    ) -> Option<PredictedTime> {
        let cubes = estimate.cubes? as f64;
        let staging = estimate.staging.as_ref()?;
        let work = estimate.work.as_ref()?;
        let compute_rate = positive_rate(match work.instruction {
            ArithmeticInstruction::Vector => rates.vector_ops_per_s,
            ArithmeticInstruction::PackedDot => {
                positive_rate(rates.packed_dot_ops_per_s).or(rates.vector_ops_per_s)
            }
            ArithmeticInstruction::Matrix => rates.matrix_ops_per_s,
        })?;
        let memory_rate = positive_rate(rates.memory_bytes_per_s)?;

        let wave_scale = occupancy.map_or(1.0, |occ| occ.wave_utilization_penalty);
        let sm_eff = occupancy.map_or(1.0, |occ| occ.sm_efficiency);
        let effective_cubes = cubes * wave_scale;

        let compute_ns =
            (staging.operations * effective_cubes) / (compute_rate * sm_eff) * NANOS_PER_SECOND;
        let (kloop_bytes, carry_bytes) = split_kloop_and_carry_bytes(staging);
        let base_memory_ns =
            (kloop_bytes as f64 * effective_cubes) / (memory_rate * sm_eff) * NANOS_PER_SECOND;
        let shared_memory_ns =
            predict_shared_ns(staging, effective_cubes, rates.shared_memory_bytes_per_s)? / sm_eff;

        // Non-overlapped carry/atomic drain overhead for split-K / persistent last-arrival
        // kernels (`drain_atomics > 0`): partial-sum workspace read/write (`carry_bytes`, excluded
        // from `base_memory_ns` to avoid double-counting) and global arrival synchronization
        // execute at tile completion outside the overlapped K-loop and serialize on the
        // last-arriving worker. Global atomic fence latency is scaled from per-SM memory bandwidth
        // rather than a hardcoded wall-clock constant.
        let sm_scale = occupancy
            .and_then(|occ| occ.sm_count)
            .map_or(1.0, |sm| sm as f64);
        let drain_sync_ns = if staging.drain_atomics > 0 {
            let carry_mem_ns =
                (carry_bytes as f64 * effective_cubes) / (memory_rate * sm_eff) * NANOS_PER_SECOND;
            // ~96 KiB equivalent per-SM global-memory round-trip per serialized atomic arrival.
            let per_atomic_ns = (98_304.0 * sm_scale / memory_rate) * NANOS_PER_SECOND;
            let atomic_fence_ns = (staging.drain_atomics as f64) * wave_scale * per_atomic_ns;
            carry_mem_ns + atomic_fence_ns
        } else {
            0.0
        };

        // Per-stage cube-wide barrier synchronization (`__syncthreads` / async stage wait) for
        // shared-memory staged loops: derived from per-SM shared-memory throughput (~8 KiB
        // equivalent barrier turnaround per SM) so deeper K-stages amortize barrier cost cleanly
        // across GPU generations.
        let stage_barrier_ns = if estimate.cube.shared_memory > 0 && staging.stages > 1 {
            let waves = occupancy.map_or(1.0, |occ| occ.waves.max(1) as f64);
            let shared_rate =
                positive_rate(rates.shared_memory_bytes_per_s).unwrap_or(memory_rate * 16.0);
            let per_stage_ns = (8_192.0 * sm_scale / shared_rate) * NANOS_PER_SECOND;
            (staging.stages as f64) * waves * per_stage_ns
        } else {
            0.0
        };

        // Register-spill local-memory traffic: each spilled 32-bit register writes and reloads
        // 4 bytes (8 bytes round-trip) per active unit per K-stage, and serializes register-
        // dependent arithmetic inside the inner loop (unoverlapped stall penalty).
        let (spill_mem_ns, spill_stall_ns) = match occupancy {
            Some(occ) if occ.spilled_registers_per_unit > 0 => {
                let spill_bytes_per_cube = (occ.spilled_registers_per_unit as f64)
                    * 8.0
                    * (estimate.cube.units.max(1) as f64)
                    * (staging.stages.max(1) as f64);
                let mem_ns =
                    (spill_bytes_per_cube * effective_cubes) / memory_rate * NANOS_PER_SECOND;
                // Local-memory round-trips cannot hide behind async staging overlap and stall the
                // dependent inner-loop math pipelines.
                (mem_ns, mem_ns * 4.0)
            }
            _ => (0.0, 0.0),
        };

        let carry_mem_only_ns = if staging.drain_atomics > 0 {
            (carry_bytes as f64 * effective_cubes) / (memory_rate * sm_eff) * NANOS_PER_SECOND
        } else {
            0.0
        };
        let memory_ns = base_memory_ns + carry_mem_only_ns + spill_mem_ns;
        let resident = occupancy.map_or(1, |occ| occ.resident_cubes_per_sm);
        let overlap = overlap_ratio(staging, &self.coefficients, resident).clamp(0.0, 1.0);
        let peak = compute_ns.max(base_memory_ns).max(shared_memory_ns);
        let serial = compute_ns + base_memory_ns + shared_memory_ns;
        let total_ns = (serial - overlap * (serial - peak))
            + stage_barrier_ns
            + drain_sync_ns
            + spill_mem_ns
            + spill_stall_ns;

        Some(PredictedTime {
            total_ns,
            compute_ns,
            memory_ns,
            shared_memory_ns,
        })
    }
}

fn positive_rate(rate: Option<f64>) -> Option<f64> {
    rate.filter(|value| value.is_finite() && *value > 0.0)
}

fn split_kloop_and_carry_bytes(staging: &CubeStaging) -> (u64, u64) {
    let total = staging
        .reads
        .iter()
        .chain(staging.writes.iter())
        .fold(0u64, |acc, stream| acc.saturating_add(stream.bytes));
    if staging.drain_atomics == 0 {
        return (total, 0);
    }
    let carry = staging
        .reads
        .get(2)
        .map_or(0, |s| s.bytes)
        .saturating_add(staging.writes.get(1).map_or(0, |s| s.bytes));
    (total.saturating_sub(carry), carry)
}

fn predict_shared_ns(staging: &CubeStaging, cubes: f64, rate: Option<f64>) -> Option<f64> {
    let shared_bytes = staging.shared_reads.saturating_add(staging.shared_writes);
    if shared_bytes == 0 {
        return Some(0.0);
    }
    let shared_rate = positive_rate(rate)?;
    Some((shared_bytes as f64 * cubes) / shared_rate * NANOS_PER_SECOND)
}

fn overlap_ratio(
    staging: &CubeStaging,
    coefficients: &CostModelCoefficients,
    resident_cubes_per_sm: u32,
) -> f64 {
    match (
        staging.filled_by_units(),
        staging.fill,
        staging.pipelining.stage_count(),
    ) {
        // Single-stage async copy cannot pipeline stage N+1 within a single cube, so it trails
        // multi-stage async copy, but still avoids unit-load stalls and hides barrier latency
        // across concurrent resident cubes on the same SM.
        (false, _, 1) => {
            if resident_cubes_per_sm >= 2 {
                0.5 * (coefficients.unit_multi_stage_overlap_ratio
                    + coefficients.engine_overlap_ratio)
            } else {
                coefficients.unit_multi_stage_overlap_ratio
            }
        }
        (false, _, _) => coefficients.engine_overlap_ratio,
        (true, MoveFill::Decoded { .. }, _) => coefficients.unit_decoded_overlap_ratio,
        (true, _, 1) => coefficients.unit_single_stage_overlap_ratio,
        (true, _, _) => coefficients.unit_multi_stage_overlap_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::VectorSize;
    use cubecl::tile::launch::CopyEngine;
    use cubecl::tile::stage::Pipelining;
    use cubek_std::devices;
    use cubek_std::microkernel::{CubeFootprint, GlobalStream, UnitWork};

    fn coefficients() -> CostModelCoefficients {
        CostModelCoefficients {
            unit_single_stage_overlap_ratio: 0.25,
            unit_multi_stage_overlap_ratio: 0.75,
            unit_decoded_overlap_ratio: 0.25,
            engine_overlap_ratio: 1.0,
        }
    }

    fn sm86_like_props(sm_count: u32) -> HardwareProperties {
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: Some(255),
            max_registers_per_sm: Some(65_536),
            max_registers_per_cube: Some(65_536),
            register_alloc_granularity: Some(256),
            max_shared_memory_per_sm: Some(100 * 1024),
            max_cubes_per_sm: Some(16),
            max_units_per_sm: Some(1536),
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 1024,
            max_shared_memory_size: 99 * 1024,
            max_cube_count: (u32::MAX, 65535, 65535),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            num_streaming_multiprocessors: Some(sm_count),
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: Some(5 * 1024 * 1024),
            num_tensor_cores: Some(4),
            min_tensor_cores_dim: Some(8),
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        }
    }

    fn rates() -> HardwareRates {
        HardwareRates {
            vector_ops_per_s: Some(30.0e12),
            packed_dot_ops_per_s: Some(60.0e12),
            matrix_ops_per_s: Some(120.0e12),
            memory_bytes_per_s: Some(760.0e9),
            shared_memory_bytes_per_s: Some(14.0e12),
        }
    }

    fn estimate(cubes: u64, ops: f64, bytes: u64) -> KernelEstimate {
        KernelEstimate {
            cubes: Some(cubes),
            cube: CubeFootprint {
                units: 32,
                shared_memory: 0,
            },
            demand: None,
            staging: Some(CubeStaging {
                operations: ops,
                reads: vec![GlobalStream::new(bytes, 128)],
                writes: vec![],
                stages: 1,
                slot_count: 1,
                drain_atomics: 0,
                shared_reads: 0,
                shared_writes: 0,
                pipelining: Pipelining::SINGLE,
                engine: CopyEngine::Units,
                fill: MoveFill::AsStored,
            }),
            work: Some(UnitWork {
                instruction: ArithmeticInstruction::Vector,
                registers: 16,
            }),
        }
    }

    #[test]
    fn returns_none_when_hardware_omits_rates() {
        let predictor = TimePredictor::new(coefficients());
        assert_eq!(
            predictor.predict(&devices::h100(), &estimate(1, 1024.0, 1024)),
            None
        );
    }

    #[test]
    fn returns_none_when_estimate_or_rate_is_missing() {
        let predictor = TimePredictor::new(coefficients());
        let rates = HardwareRates {
            vector_ops_per_s: Some(1.0e12),
            packed_dot_ops_per_s: None,
            matrix_ops_per_s: None,
            memory_bytes_per_s: Some(1.0e12),
            shared_memory_bytes_per_s: Some(1.0e13),
        };
        let mut missing_cubes = estimate(1, 1024.0, 1024);
        missing_cubes.cubes = None;
        assert_eq!(predictor.predict_with_rates(&missing_cubes, &rates), None);

        let missing_mem = HardwareRates {
            memory_bytes_per_s: None,
            ..rates
        };
        assert_eq!(
            predictor.predict_with_rates(&estimate(1, 1024.0, 1024), &missing_mem),
            None
        );
    }

    #[test]
    fn packed_dots_are_timed_at_their_own_rate_where_it_is_reported() {
        let predictor = TimePredictor::new(coefficients());
        let mut estimate = estimate(4, 4.0e6, 512);
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::PackedDot,
            registers: 16,
        });
        let unmeasured = HardwareRates {
            vector_ops_per_s: Some(1.0e12),
            memory_bytes_per_s: Some(1.0e12),
            ..HardwareRates::default()
        };
        let measured = HardwareRates {
            packed_dot_ops_per_s: Some(4.0e12),
            ..unmeasured
        };
        let compute_ns = |rates| {
            predictor
                .predict_with_rates(&estimate, rates)
                .expect("complete estimate and rates")
                .compute_ns
        };
        assert_eq!(compute_ns(&unmeasured), 16_000.0);
        assert_eq!(compute_ns(&measured), 4_000.0);
    }

    #[test]
    fn predicted_time_is_monotone_in_work() {
        let predictor = TimePredictor::new(coefficients());
        let rates = rates();
        let small = predictor
            .predict_with_rates(&estimate(4, 1024.0, 512), &rates)
            .expect("complete estimate and rates");
        let large = predictor
            .predict_with_rates(&estimate(4, 4096.0, 2048), &rates)
            .expect("complete estimate and rates");
        assert!(small.total_ns < large.total_ns);
    }

    #[test]
    fn cube_register_file_overflow_demotes_spilling_candidate_while_staying_legal() {
        let hw = sm86_like_props(68);
        let predictor = TimePredictor::new(coefficients());
        let r = rates();

        // 512 units * 160 regs = 81,920 > 65,536 regs/block (spills 32 regs/unit), even though
        // per-unit 160 <= 255. Still physically legal (returns Some), but heavily penalized.
        let mut spilling = estimate(2048, 1.2e8, 3_000_000);
        spilling.cube = CubeFootprint {
            units: 512,
            shared_memory: 24_576,
        };
        spilling.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: 160,
        });
        spilling.staging.as_mut().unwrap().stages = 192;

        // 256 units * 160 regs = 40,960 <= 65,536 (0 spills), 4096 cubes covering same work.
        let mut fitting = estimate(4096, 0.6e8, 1_500_000);
        fitting.cube = CubeFootprint {
            units: 256,
            shared_memory: 36_864,
        };
        fitting.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: 160,
        });
        fitting.staging.as_mut().unwrap().stages = 192;

        let occ_spill = TimePredictor::analyze_occupancy(&hw, &spilling).unwrap();
        assert_eq!(occ_spill.registers_per_cube, 81_920);
        assert_eq!(occ_spill.spilled_registers_per_unit, 32);
        assert_eq!(occ_spill.resident_cubes_per_sm, 1);

        let occ_fit = TimePredictor::analyze_occupancy(&hw, &fitting).unwrap();
        assert_eq!(occ_fit.registers_per_cube, 40_960);
        assert_eq!(occ_fit.spilled_registers_per_unit, 0);

        let t_spill = predictor
            .predict_with_properties(&hw, &spilling, &r)
            .unwrap();
        let t_fit = predictor
            .predict_with_properties(&hw, &fitting, &r)
            .unwrap();
        assert!(
            t_fit.total_ns < t_spill.total_ns,
            "fitting ({:.1} ns) must beat spilling ({:.1} ns)",
            t_fit.total_ns,
            t_spill.total_ns
        );
    }

    #[test]
    fn warp_register_granularity_and_shared_memory_bound_residency() {
        let hw = sm86_like_props(68);
        // 130 regs/unit * 32 = 4160 -> rounded up to multiple of 256 => 4352 regs/warp.
        // 4 warps (128 units) => 17,408 regs/cube => floor(65536 / 17408) = 3 by regs.
        // 48 KiB shared memory => floor(100 KiB / 48 KiB) = 2 by smem => resident = 2.
        let mut est = estimate(136, 1.0e6, 4096);
        est.cube = CubeFootprint {
            units: 128,
            shared_memory: 48 * 1024,
        };
        est.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: 130,
        });
        let occ = TimePredictor::analyze_occupancy(&hw, &est).unwrap();
        assert_eq!(occ.registers_per_plane, 4352);
        assert_eq!(occ.registers_per_cube, 17_408);
        assert_eq!(occ.spilled_registers_per_unit, 0);
        assert_eq!(occ.resident_cubes_per_sm, 2);
        assert_eq!(occ.waves, 1);
    }

    #[test]
    fn wave_quantization_prefers_higher_sm_utilization_on_skinny_contraction() {
        let hw = sm86_like_props(68);
        let predictor = TimePredictor::new(coefficients());
        let r = rates();

        // Under-filled grid: 16 cubes on 68 SMs (only 23.5% of SMs active).
        let mut underfilled = estimate(16, 1.34e8, 2_100_000);
        underfilled.cube = CubeFootprint {
            units: 256,
            shared_memory: 15_360,
        };
        underfilled.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: 88,
        });
        underfilled.staging.as_mut().unwrap().stages = 256;

        // Well-filled grid: 128 cubes on 68 SMs (2x more global traffic per output due to smaller
        // tile, but saturates all 68 SMs).
        let mut filled = estimate(128, 0.168e8, 525_000);
        filled.cube = CubeFootprint {
            units: 128,
            shared_memory: 36_864,
        };
        filled.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: 88,
        });
        filled.staging.as_mut().unwrap().stages = 256;
        filled.staging.as_mut().unwrap().pipelining = Pipelining::DOUBLE;
        filled.staging.as_mut().unwrap().engine = CopyEngine::AsyncCopy;

        let occ_u = TimePredictor::analyze_occupancy(&hw, &underfilled).unwrap();
        let occ_f = TimePredictor::analyze_occupancy(&hw, &filled).unwrap();
        assert!((occ_u.wave_utilization_penalty - 4.25).abs() < 1e-6);
        assert!(occ_f.wave_utilization_penalty < 1.1);

        let t_u = predictor
            .predict_with_properties(&hw, &underfilled, &r)
            .unwrap();
        let t_f = predictor.predict_with_properties(&hw, &filled, &r).unwrap();
        assert!(
            t_f.total_ns < t_u.total_ns,
            "filled ({:.1} ns) must beat underfilled ({:.1} ns)",
            t_f.total_ns,
            t_u.total_ns
        );
    }

    #[test]
    fn single_stage_async_copy_does_not_claim_full_overlap() {
        let predictor = TimePredictor::new(coefficients());
        let r = rates();
        let mut single = estimate(68, 1.0e8, 1_000_000);
        single.staging.as_mut().unwrap().engine = CopyEngine::AsyncCopy;
        single.staging.as_mut().unwrap().pipelining = Pipelining::SINGLE;

        let mut double = single.clone();
        double.staging.as_mut().unwrap().pipelining = Pipelining::DOUBLE;

        let t1 = predictor.predict_with_rates(&single, &r).unwrap();
        let t2 = predictor.predict_with_rates(&double, &r).unwrap();
        assert!(
            t2.total_ns < t1.total_ns,
            "double-buffered async copy ({:.1} ns) must predict faster than single-stage ({:.1} ns)",
            t2.total_ns,
            t1.total_ns
        );
    }

    #[test]
    fn shortlist_indices_preserves_structural_family_diversity() {
        // Four tied variants of one family (cubes=160, u=128, reg=160, pipe=1) followed by
        // distinct tile shapes (cubes=96, u=256) and double-buffered (pipe=2).
        let mut fam_a = estimate(160, 2.0e7, 360_000);
        fam_a.cube = CubeFootprint {
            units: 128,
            shared_memory: 24_576,
        };
        fam_a.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: 160,
        });

        let mut fam_b = fam_a.clone();
        fam_b.cubes = Some(96);
        fam_b.cube.units = 256;

        let mut fam_c = fam_a.clone();
        fam_c.staging.as_mut().unwrap().pipelining = Pipelining::DOUBLE;

        let ranked = vec![
            (0, 100.0, &fam_a),
            (1, 100.5, &fam_a),
            (2, 101.0, &fam_a),
            (3, 101.5, &fam_a),
            (4, 102.0, &fam_b),
            (5, 103.0, &fam_c),
        ];
        let picked = TimePredictor::shortlist_indices(&ranked, 4);
        assert_eq!(picked, vec![0, 4, 5, 1]);
    }

    #[test]
    fn deeper_k_stages_amortize_cube_barrier_cost() {
        let hw = sm86_like_props(68);
        let predictor = TimePredictor::new(coefficients());
        let r = rates();

        let mut shallow = estimate(136, 4.0e7, 500_000);
        shallow.cube = CubeFootprint {
            units: 256,
            shared_memory: 18_432,
        };
        shallow.staging.as_mut().unwrap().stages = 40;
        shallow.staging.as_mut().unwrap().engine = CopyEngine::AsyncCopy;

        let mut deep = shallow.clone();
        deep.cube.shared_memory = 36_864;
        deep.staging.as_mut().unwrap().stages = 20;

        let t_shallow = predictor
            .predict_with_properties(&hw, &shallow, &r)
            .unwrap();
        let t_deep = predictor.predict_with_properties(&hw, &deep, &r).unwrap();
        assert!(
            t_deep.total_ns < t_shallow.total_ns,
            "deeper K-stage ({:.1} ns) should beat shallower ({:.1} ns)",
            t_deep.total_ns,
            t_shallow.total_ns
        );
    }

    #[test]
    fn drain_atomics_penalizes_unnecessary_split_k_when_grid_already_fills_sms() {
        let hw = sm86_like_props(68);
        let predictor = TimePredictor::new(coefficients());
        let r = rates();

        let mut cube_staged = estimate(136, 4.0e7, 500_000);
        cube_staged.cube = CubeFootprint {
            units: 256,
            shared_memory: 36_864,
        };
        cube_staged.staging.as_mut().unwrap().stages = 20;
        cube_staged.staging.as_mut().unwrap().engine = CopyEngine::AsyncCopy;

        let mut split_k = cube_staged.clone();
        split_k.staging.as_mut().unwrap().drain_atomics = 4;

        let t_cube = predictor
            .predict_with_properties(&hw, &cube_staged, &r)
            .unwrap();
        let t_split = predictor
            .predict_with_properties(&hw, &split_k, &r)
            .unwrap();
        assert!(
            t_cube.total_ns < t_split.total_ns,
            "saturated cube-staged ({:.1} ns) must beat split-K with drain atomics ({:.1} ns)",
            t_cube.total_ns,
            t_split.total_ns
        );
    }
}
