//! Generalized per-unit register retention (`HeldRow`) and register-budget sizing.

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
}
