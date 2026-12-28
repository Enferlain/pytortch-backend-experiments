//! Generalized per-unit register retention (`HeldRow`) and register-budget sizing.

use crate::compose::ComposeSpec;
use cubecl::{self as cubecl, CubeType, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, UnitWork};

/// How an owner's units retain lines of one row in registers between Stage 0 and Stage 1:
/// each of `units` units holds at most `lines_per_unit` strided lines (`unit + i * units`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComposeHeldShape {
    /// Comptime upper bound on lines held per unit (`1..=MAX_LINES_PER_UNIT`).
    pub lines_per_unit: usize,
    /// Units cooperatively sharing one row.
    pub units: usize,
    /// Whether `lines_per_row == lines_per_unit * units`, allowing branch-free unrolled loops.
    pub exact_multiple: bool,
}

impl ComposeHeldShape {
    /// Maximum lines one unit may hold in registers. Above this cap, unrolled compile time and
    /// register pressure dominate and `Streaming` takes over.
    pub const MAX_LINES_PER_UNIT: usize = 16;

    /// Conservative per-unit 32-bit register budget for held live slots alone on small cubes
    /// (`<= 128` units/cube); wider cubes tighten this ceiling proportionally to their
    /// `__launch_bounds__(units_per_cube)` hardware register limit (`65536 / units_per_cube`,
    /// capped at 255/thread — e.g. `128` regs/thread at 512 units/cube -> `<= 32` held regs).
    pub const MAX_HELD_REGISTERS: u32 = 64;

    /// Per-unit held register budget given the cube's total thread count (`units_per_cube`) and
    /// barrier count (`barrier_count`).
    ///
    /// Multi-barrier compositions (`barrier_count >= 2`) pay `barrier_count + 1 >= 3` full global
    /// memory read passes when forced into `Streaming`, so on small cubes (`<= 128` units/cube,
    /// where the hardware register ceiling is 255/thread) allowing up to 96 held registers keeps
    /// high-live multi-barrier bodies single-pass with zero local spills.
    pub fn max_held_registers_for_cube_and_barriers(
        units_per_cube: usize,
        barrier_count: usize,
    ) -> u32 {
        if units_per_cube >= 1024 {
            16
        } else if units_per_cube >= 512 {
            32
        } else if units_per_cube >= 256 {
            48
        } else if barrier_count >= 2 {
            96
        } else {
            Self::MAX_HELD_REGISTERS
        }
    }

    /// Per-unit held register budget given the cube's total thread count (`units_per_cube`).
    pub fn max_held_registers_for_cube(units_per_cube: usize) -> u32 {
        Self::max_held_registers_for_cube_and_barriers(units_per_cube, 1)
    }

    /// Constructs a [`ComposeHeldShape`] for `lines_per_row` lines shared by `units` units,
    /// returning `None` if `lines_per_row == 0`, `units == 0`, `lines_per_unit` exceeds
    /// [`MAX_LINES_PER_UNIT`](Self::MAX_LINES_PER_UNIT), or the held live bytes exceed the
    /// non-spilling per-unit register budget on `hw`.
    pub fn fit(
        hw: &Hardware,
        lines_per_row: usize,
        units: usize,
        vector_width: usize,
        live_bytes_per_elem: usize,
    ) -> Option<Self> {
        Self::fit_with_storage(
            hw,
            lines_per_row,
            units,
            units,
            vector_width,
            live_bytes_per_elem,
            4,
        )
    }

    /// Per-unit register budget for accumulator + working-temporary registers in `Streaming` mode
    /// given `units_per_cube` (`__launch_bounds__` hardware ceiling minus base addressing/epilogue
    /// overhead).
    pub fn max_streaming_registers_for_cube(hw: &Hardware, units_per_cube: usize) -> u32 {
        let cube_cap = if units_per_cube >= 1024 {
            36
        } else if units_per_cube >= 512 {
            80
        } else if units_per_cube >= 256 {
            128
        } else {
            160
        };
        match hw.properties.hardware.vector_register_count {
            Some(vregs) => {
                let words_per_vreg = (hw.properties.hardware.load_width / 32).max(1);
                let scalar_regs = vregs.saturating_mul(words_per_vreg);
                (scalar_regs.saturating_mul(3) / 4).min(cube_cap)
            }
            None => cube_cap,
        }
    }

    /// Whether `spec`'s coupled accumulator + temporary registers fit within the non-spilling
    /// `Streaming` register budget for `units_per_cube` on `hw`.
    ///
    /// Scalar-only specs preserve Milestone 1/2A streaming admission unconditionally.
    pub fn fits_streaming_registers(
        hw: &Hardware,
        units_per_cube: usize,
        vector_width: usize,
        acc_regs_per_lane: u32,
        spec: &ComposeSpec,
    ) -> bool {
        if !spec.has_welford() && !spec.has_indexed() && !spec.has_online_softmax() {
            return true;
        }
        let acc_and_temp = spec.max_streaming_acc_and_temp_regs(vector_width, acc_regs_per_lane);
        let extra_outer =
            u32::try_from(spec.total_outer_live_words.saturating_sub(2)).unwrap_or(u32::MAX);
        let total = acc_and_temp.saturating_add(extra_outer);
        total <= Self::max_streaming_registers_for_cube(hw, units_per_cube)
    }

    /// Constructs a [`ComposeHeldShape`] accounting for full [`ComposeSpec`] internal accumulator
    /// state arity, coupled working-temporary register pressure, held live slots, and persistent
    /// outer broadcast words.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_for_spec(
        hw: &Hardware,
        lines_per_row: usize,
        units: usize,
        units_per_cube: usize,
        vector_width: usize,
        held_regs_per_elem: usize,
        acc_regs_per_lane: u32,
        spec: &ComposeSpec,
    ) -> Option<Self> {
        if lines_per_row == 0 || units == 0 {
            return None;
        }
        let lines_per_unit = lines_per_row.div_ceil(units);
        if lines_per_unit > Self::MAX_LINES_PER_UNIT {
            return None;
        }
        let shape = Self {
            lines_per_unit,
            units,
            exact_multiple: lines_per_row.is_multiple_of(units),
        };
        if !shape.fits_registers_for_spec(
            hw,
            units_per_cube,
            vector_width,
            held_regs_per_elem,
            acc_regs_per_lane,
            spec,
        ) {
            return None;
        }
        Some(shape)
    }

    /// Like [`Self::fit_for_regs`], also taking `barrier_count` so multi-barrier compositions
    /// (`barrier_count >= 2`) can use the relaxed small-cube held-register ceiling before paying
    /// `K + 1 >= 3` streaming DRAM passes.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_for_barriers(
        hw: &Hardware,
        lines_per_row: usize,
        units: usize,
        units_per_cube: usize,
        vector_width: usize,
        held_regs_per_elem: usize,
        max_items_per_barrier: usize,
        total_outer_live_words: usize,
        barrier_count: usize,
    ) -> Option<Self> {
        if lines_per_row == 0 || units == 0 {
            return None;
        }
        let lines_per_unit = lines_per_row.div_ceil(units);
        if lines_per_unit > Self::MAX_LINES_PER_UNIT {
            return None;
        }
        let shape = Self {
            lines_per_unit,
            units,
            exact_multiple: lines_per_row.is_multiple_of(units),
        };
        if !shape.fits_registers_for_barriers(
            hw,
            units_per_cube,
            vector_width,
            held_regs_per_elem,
            max_items_per_barrier,
            total_outer_live_words,
            barrier_count,
        ) {
            return None;
        }
        Some(shape)
    }

    /// Like [`Self::fit_for_compose`], taking an explicit per-element 32-bit register count
    /// (`held_regs_per_elem`, e.g. from [`RetentionSummary::held_regs_per_elem`]) so heterogeneous
    /// held slot lists (`[bf16, f32]`, `[bf16, bf16]`, etc.) are budgeted accurately.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_for_regs(
        hw: &Hardware,
        lines_per_row: usize,
        units: usize,
        units_per_cube: usize,
        vector_width: usize,
        held_regs_per_elem: usize,
        max_items_per_barrier: usize,
        total_outer_live_words: usize,
    ) -> Option<Self> {
        Self::fit_for_barriers(
            hw,
            lines_per_row,
            units,
            units_per_cube,
            vector_width,
            held_regs_per_elem,
            max_items_per_barrier,
            total_outer_live_words,
            1,
        )
    }

    /// Like [`Self::fit_with_storage`], also accounting for extra accumulator registers when
    /// `max_items_per_barrier > 1` and broadcast outer words (`total_outer_live_words`).
    #[allow(clippy::too_many_arguments)]
    pub fn fit_for_compose(
        hw: &Hardware,
        lines_per_row: usize,
        units: usize,
        units_per_cube: usize,
        vector_width: usize,
        live_bytes_per_elem: usize,
        storage_bytes: usize,
        max_items_per_barrier: usize,
        total_outer_live_words: usize,
    ) -> Option<Self> {
        let regs_per_elem = live_bytes_per_elem.div_ceil(storage_bytes.clamp(1, 4));
        Self::fit_for_regs(
            hw,
            lines_per_row,
            units,
            units_per_cube,
            vector_width,
            regs_per_elem,
            max_items_per_barrier,
            total_outer_live_words,
        )
    }

    /// Like [`Self::fit`], taking the cube's total `units_per_cube` (for `__launch_bounds__`
    /// register-ceiling scaling) and `storage_bytes` (for unpacked sub-word register pressure
    /// when `storage_bytes < 4`).
    pub fn fit_with_storage(
        hw: &Hardware,
        lines_per_row: usize,
        units: usize,
        units_per_cube: usize,
        vector_width: usize,
        live_bytes_per_elem: usize,
        storage_bytes: usize,
    ) -> Option<Self> {
        Self::fit_for_compose(
            hw,
            lines_per_row,
            units,
            units_per_cube,
            vector_width,
            live_bytes_per_elem,
            storage_bytes,
            1,
            0,
        )
    }

    /// Estimated 32-bit registers consumed per unit by the retained live slots (assuming 32-bit
    /// packing).
    pub fn held_registers(&self, vector_width: usize, live_bytes_per_elem: usize) -> u32 {
        self.held_registers_with_storage(vector_width, live_bytes_per_elem, 4)
    }

    /// Estimated 32-bit registers consumed per unit by the retained live slots, accounting for
    /// unpacked sub-word storage (`storage_bytes < 4`).
    pub fn held_registers_with_storage(
        &self,
        vector_width: usize,
        live_bytes_per_elem: usize,
        storage_bytes: usize,
    ) -> u32 {
        let slot_divisor = storage_bytes.clamp(1, 4);
        let regs_per_elem = live_bytes_per_elem.div_ceil(slot_divisor);
        let regs = self
            .lines_per_unit
            .saturating_mul(vector_width)
            .saturating_mul(regs_per_elem);
        u32::try_from(regs).unwrap_or(u32::MAX)
    }

    /// Whether the held live slots fit within the conservative non-spilling register budget.
    pub fn fits_registers(
        &self,
        hw: &Hardware,
        vector_width: usize,
        live_bytes_per_elem: usize,
    ) -> bool {
        self.fits_registers_with_storage(hw, self.units, vector_width, live_bytes_per_elem, 4)
    }

    /// Whether `held_regs_per_elem` held slots plus `spec`'s coupled accumulator state,
    /// working-temporary, and persistent outer-broadcast register pressure fit within the
    /// conservative non-spilling register budget.
    pub fn fits_registers_for_spec(
        &self,
        hw: &Hardware,
        units_per_cube: usize,
        vector_width: usize,
        held_regs_per_elem: usize,
        acc_regs_per_lane: u32,
        spec: &ComposeSpec,
    ) -> bool {
        let held = u32::try_from(
            self.lines_per_unit
                .saturating_mul(vector_width)
                .saturating_mul(held_regs_per_elem),
        )
        .unwrap_or(u32::MAX);
        let scalar_chains = if self.lines_per_unit <= 3 {
            1u32
        } else if self.lines_per_unit <= 7 {
            2u32
        } else {
            4u32
        };
        let extra_acc_and_temp = spec.max_held_extra_acc_and_temp_regs(
            vector_width,
            scalar_chains,
            acc_regs_per_lane,
            self.lines_per_unit,
        );
        let extra_outer =
            u32::try_from(spec.total_outer_live_words.saturating_sub(2)).unwrap_or(u32::MAX);
        let total = held
            .saturating_add(extra_acc_and_temp)
            .saturating_add(extra_outer);
        let cube_cap = Self::max_held_registers_for_cube_and_barriers(
            units_per_cube,
            spec.barrier_count().max(1),
        );
        let hw_cap = match hw.properties.hardware.vector_register_count {
            Some(vregs) => {
                let words_per_vreg = (hw.properties.hardware.load_width / 32).max(1);
                let scalar_regs = vregs.saturating_mul(words_per_vreg);
                (scalar_regs / 2).min(cube_cap)
            }
            None => cube_cap,
        };
        total <= hw_cap
    }

    /// Like [`Self::fits_registers_for_regs`], also taking `barrier_count`.
    #[allow(clippy::too_many_arguments)]
    pub fn fits_registers_for_barriers(
        &self,
        hw: &Hardware,
        units_per_cube: usize,
        vector_width: usize,
        held_regs_per_elem: usize,
        max_items_per_barrier: usize,
        total_outer_live_words: usize,
        barrier_count: usize,
    ) -> bool {
        let held = u32::try_from(
            self.lines_per_unit
                .saturating_mul(vector_width)
                .saturating_mul(held_regs_per_elem),
        )
        .unwrap_or(u32::MAX);
        let accs_per_item = if self.lines_per_unit <= 3 {
            1u32
        } else if self.lines_per_unit <= 7 {
            2u32
        } else {
            4u32
        };
        let extra_acc =
            (max_items_per_barrier.saturating_sub(1) as u32).saturating_mul(accs_per_item);
        let extra_outer = total_outer_live_words.saturating_sub(2) as u32;
        let total = held.saturating_add(extra_acc).saturating_add(extra_outer);
        let cube_cap =
            Self::max_held_registers_for_cube_and_barriers(units_per_cube, barrier_count);
        let hw_cap = match hw.properties.hardware.vector_register_count {
            Some(vregs) => {
                // On targets that explicitly state a small vector register file (e.g. CPUs),
                // keep held slots within half the register file.
                let words_per_vreg = (hw.properties.hardware.load_width / 32).max(1);
                let scalar_regs = vregs.saturating_mul(words_per_vreg);
                (scalar_regs / 2).min(cube_cap)
            }
            None => cube_cap,
        };
        total <= hw_cap
    }

    /// Whether `held_regs_per_elem` held slots plus parallel-accumulator and outer-broadcast
    /// overhead fit within the conservative non-spilling register budget.
    pub fn fits_registers_for_regs(
        &self,
        hw: &Hardware,
        units_per_cube: usize,
        vector_width: usize,
        held_regs_per_elem: usize,
        max_items_per_barrier: usize,
        total_outer_live_words: usize,
    ) -> bool {
        self.fits_registers_for_barriers(
            hw,
            units_per_cube,
            vector_width,
            held_regs_per_elem,
            max_items_per_barrier,
            total_outer_live_words,
            1,
        )
    }

    /// Whether the held live slots plus parallel-accumulator and outer-broadcast overhead fit
    /// within the conservative non-spilling register budget.
    #[allow(clippy::too_many_arguments)]
    pub fn fits_registers_for_compose(
        &self,
        hw: &Hardware,
        units_per_cube: usize,
        vector_width: usize,
        live_bytes_per_elem: usize,
        storage_bytes: usize,
        max_items_per_barrier: usize,
        total_outer_live_words: usize,
    ) -> bool {
        let regs_per_elem = live_bytes_per_elem.div_ceil(storage_bytes.clamp(1, 4));
        self.fits_registers_for_regs(
            hw,
            units_per_cube,
            vector_width,
            regs_per_elem,
            max_items_per_barrier,
            total_outer_live_words,
        )
    }

    /// Whether the held live slots fit within the conservative non-spilling register budget,
    /// accounting for `units_per_cube` (`__launch_bounds__` ceiling) and unpacked sub-word
    /// storage (`storage_bytes < 4`).
    pub fn fits_registers_with_storage(
        &self,
        hw: &Hardware,
        units_per_cube: usize,
        vector_width: usize,
        live_bytes_per_elem: usize,
        storage_bytes: usize,
    ) -> bool {
        self.fits_registers_for_compose(
            hw,
            units_per_cube,
            vector_width,
            live_bytes_per_elem,
            storage_bytes,
            1,
            0,
        )
    }

    /// Estimated [`UnitWork`] for one unit holding `live_bytes_per_elem` bytes per element at
    /// `vector_width` lanes per line, plus accumulator overhead.
    pub fn unit_work(&self, vector_width: usize, live_bytes_per_elem: usize) -> UnitWork {
        self.unit_work_with_storage(vector_width, live_bytes_per_elem, 4)
    }

    /// Estimated [`UnitWork`] accounting for unpacked sub-32-bit storage (`storage_bytes < 4`).
    pub fn unit_work_with_storage(
        &self,
        vector_width: usize,
        live_bytes_per_elem: usize,
        storage_bytes: usize,
    ) -> UnitWork {
        let acc_regs = (vector_width * 2).max(4) as u32;
        UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.held_registers_with_storage(
                vector_width,
                live_bytes_per_elem,
                storage_bytes,
            ) + acc_regs,
        }
    }
}

/// One unit's retained lines for a row, stored as compile-time SSA register slots via
/// [`Sequence<T>`] so heterogeneous or multi-vector live sets never create local-memory arrays.
#[derive(CubeType)]
pub struct HeldRow<T: CubeType> {
    slots: Sequence<T>,
}

#[cube]
impl<T: CubeType> HeldRow<T> {
    /// Creates an empty [`HeldRow`] ready to receive `lines_per_unit` slots in Pass 1.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        HeldRow::<T> {
            slots: Sequence::new(),
        }
    }

    /// Appends one retained line slot during Pass 1's unrolled walk.
    pub fn push(&mut self, value: T) {
        self.slots.push(value);
    }

    /// Reads retained slot `i` (`0..lines_per_unit`) by reference during consumer/final walks.
    pub fn get(&self, #[comptime] index: usize) -> &T {
        self.slots.index(index)
    }

    /// Mutably borrows retained slot `i` (`0..lines_per_unit`) so intermediate barriers can read
    /// prior values and overwrite dead slots in-place without extra registers.
    pub fn get_mut(&mut self, #[comptime] index: usize) -> &mut T {
        self.slots.index_mut(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn held_shape_enforces_line_and_register_budgets() {
        let hw = devices::m2_pro();
        // D=4096, f32 (N=4 -> 1024 lines), 256 units -> 4 lines/unit, live=4B -> 16 regs: fits.
        let fwd = ComposeHeldShape::fit(&hw, 1024, 256, 4, 4).expect("rmsnorm_fwd 4096 fits");
        assert_eq!(fwd.lines_per_unit, 4);
        assert!(fwd.exact_multiple);
        assert_eq!(fwd.held_registers(4, 4), 16);

        // D=4096, f32 rmsnorm_dx (live=8B: dy*w + x), 256 units -> 4 lines/unit -> 32 regs: fits.
        let dx = ComposeHeldShape::fit(&hw, 1024, 256, 4, 8).expect("rmsnorm_dx 4096 fits");
        assert_eq!(dx.held_registers(4, 8), 32);

        // D=32768, f32 rmsnorm_dx (live=8B), 512 units -> 16 lines/unit -> 128 regs > 64: declines.
        assert!(ComposeHeldShape::fit(&hw, 8192, 512, 4, 8).is_none());

        // D=65536, f32 (N=4 -> 16384 lines), 512 units -> 32 lines/unit > 16: declines.
        assert!(ComposeHeldShape::fit(&hw, 16384, 512, 4, 4).is_none());

        // Uneven line count marks exact_multiple = false.
        let uneven = ComposeHeldShape::fit(&hw, 750, 256, 4, 4).expect("750 lines fits");
        assert_eq!(uneven.lines_per_unit, 3);
        assert!(!uneven.exact_multiple);
    }

    #[test]
    fn coupled_welford_accounting_enforces_held_and_streaming_budgets() {
        use crate::compose::{BarrierSpec, ComposeSpec, ReduceItemSpec};
        let hw = devices::m2_pro();
        let welford_reduce = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_reduce()], 2)],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let welford_combine = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_combine()], 0)],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };

        // f32 (N=4, acc_regs_per_lane=1): scalar-weight WelfordReduce uses (2*4 + 1) = 9 state + 2*4 = 8 temp = 17 regs.
        assert_eq!(welford_reduce.max_streaming_acc_and_temp_regs(4, 1), 17);
        // f64 (N=2, acc_regs_per_lane=2): scalar-weight WelfordReduce uses (2*2 + 1)*2 = 10 state + 2*2*2 = 8 temp = 18 regs.
        assert_eq!(welford_reduce.max_streaming_acc_and_temp_regs(2, 2), 18);
        // WelfordCombine uses 3*4 = 12 state + 4*4 = 16 temp = 28 regs (distinct from result_arity=3).
        assert_eq!(welford_combine.max_streaming_acc_and_temp_regs(4, 1), 28);
        assert_eq!(welford_combine.max_result_arity(), 3);

        // bf16 (N=8): scalar-weight WelfordReduce uses (2*8 + 1) = 17 state + 16 temp = 33 regs <= 36 ->
        // fits 1024-thread Streaming (planes=32, 8192 lanes on D=16384), while WelfordCombine (24+32=56)
        // declines 1024-thread Streaming (cap 36) to avoid spills, fitting 512-thread (cap 80).
        assert_eq!(welford_reduce.max_streaming_acc_and_temp_regs(8, 1), 33);
        assert!(ComposeHeldShape::fits_streaming_registers(
            &hw,
            1024,
            8,
            1,
            &welford_reduce
        ));
        assert!(!ComposeHeldShape::fits_streaming_registers(
            &hw,
            1024,
            8,
            1,
            &welford_combine
        ));
        assert!(ComposeHeldShape::fits_streaming_registers(
            &hw,
            512,
            8,
            1,
            &welford_combine
        ));

        // HeldRow single-line peel (lines_per_unit == 1): bf16 D=4096 (512 lines, N=8), 512 units (cap 32)
        // -> 8 held + 2 scalar extra = 10 <= 32: fits (no loop-carried Welford<Acc, 8> state)!
        assert!(
            ComposeHeldShape::fit_for_spec(&hw, 512, 512, 512, 8, 1, 1, &welford_reduce).is_some()
        );
        // HeldRow multi-line (lines_per_unit == 4): bf16 D=8192 (1024 lines, N=8), 256 units (cap 48)
        // -> 32 held + 31 = 63 > 48: declines!
        assert!(
            ComposeHeldShape::fit_for_spec(&hw, 1024, 256, 256, 8, 1, 1, &welford_reduce).is_none()
        );
        // HeldRow: f32 D=4096 (1024 lines, N=4), 512 units (cap 32) -> 8 held + 7 pairwise acc = 15 <= 32: fits.
        assert!(
            ComposeHeldShape::fit_for_spec(&hw, 1024, 512, 512, 4, 1, 1, &welford_reduce).is_some()
        );

        // Coupled OnlineSoftmaxReduce / OnlineSoftmaxCombine scalar vector-max register accounting:
        let online_reduce = ComposeSpec {
            barriers: vec![BarrierSpec::new(
                vec![ReduceItemSpec::online_softmax_reduce()],
                2,
            )],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let online_combine = ComposeSpec {
            barriers: vec![BarrierSpec::new(
                vec![ReduceItemSpec::online_softmax_combine()],
                0,
            )],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        // f32 (N=4): 2 scalar state regs + (1+1)*4 = 8 temp regs = 10 regs
        assert_eq!(online_reduce.max_streaming_acc_and_temp_regs(4, 1), 10);
        // f64 (N=2): 2*2 = 4 scalar state regs + (1+1)*2*2 = 8 temp regs = 12 regs
        assert_eq!(online_reduce.max_streaming_acc_and_temp_regs(2, 2), 12);
        // bf16 (N=8): 2 scalar state regs + (1+1)*8 = 16 temp regs = 18 <= 36 -> fits 1024-thread streaming
        assert_eq!(online_reduce.max_streaming_acc_and_temp_regs(8, 1), 18);
        assert!(ComposeHeldShape::fits_streaming_registers(
            &hw,
            1024,
            8,
            1,
            &online_reduce
        ));
        // OnlineSoftmaxCombine (input_arity=2, f32 N=4): 2 scalar state + (2+1)*4 = 12 temp = 14 regs
        assert_eq!(online_combine.max_streaming_acc_and_temp_regs(4, 1), 14);
        assert_eq!(online_combine.max_result_arity(), 2);

        // Over-budget dual OnlineSoftmaxCombine at N=8 (2*2=4 state + (4+1)*8=40 temp = 44 > 36)
        // must be rejected at 1024-thread Streaming and admitted at 512-thread (cap 80).
        let dual_combine = ComposeSpec {
            barriers: vec![BarrierSpec::new(
                vec![
                    ReduceItemSpec::online_softmax_combine(),
                    ReduceItemSpec::online_softmax_combine(),
                ],
                0,
            )],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        assert_eq!(dual_combine.max_streaming_acc_and_temp_regs(8, 1), 44);
        assert!(!ComposeHeldShape::fits_streaming_registers(
            &hw,
            1024,
            8,
            1,
            &dual_combine
        ));
        assert!(ComposeHeldShape::fits_streaming_registers(
            &hw,
            512,
            8,
            1,
            &dual_combine
        ));
    }
}
