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

    /// Conservative per-unit 32-bit register budget for held live slots alone, keeping total
    /// kernel register usage safely below local-memory spill thresholds across GPUs.
    pub const MAX_HELD_REGISTERS: u32 = 64;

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
        if !shape.fits_registers(hw, vector_width, live_bytes_per_elem) {
            return None;
        }
        Some(shape)
    }

    /// Estimated 32-bit registers consumed per unit by the retained live slots.
    pub fn held_registers(&self, vector_width: usize, live_bytes_per_elem: usize) -> u32 {
        let bytes = self
            .lines_per_unit
            .saturating_mul(vector_width)
            .saturating_mul(live_bytes_per_elem);
        u32::try_from(bytes.div_ceil(4)).unwrap_or(u32::MAX)
    }

    /// Whether the held live slots fit within the conservative non-spilling register budget.
    pub fn fits_registers(
        &self,
        hw: &Hardware,
        vector_width: usize,
        live_bytes_per_elem: usize,
    ) -> bool {
        let held = self.held_registers(vector_width, live_bytes_per_elem);
        let hw_cap = match hw.properties.hardware.vector_register_count {
            Some(vregs) => {
                // On targets that explicitly state a small vector register file (e.g. CPUs),
                // keep held slots within half the register file.
                let words_per_vreg = (hw.properties.hardware.load_width / 32).max(1);
                let scalar_regs = vregs.saturating_mul(words_per_vreg);
                (scalar_regs / 2).min(Self::MAX_HELD_REGISTERS)
            }
            None => Self::MAX_HELD_REGISTERS,
        };
        held <= hw_cap
    }

    /// Estimated [`UnitWork`] for one unit holding `live_bytes_per_elem` bytes per element at
    /// `vector_width` lanes per line, plus accumulator overhead.
    pub fn unit_work(&self, vector_width: usize, live_bytes_per_elem: usize) -> UnitWork {
        let acc_regs = (vector_width * 2).max(4) as u32;
        UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.held_registers(vector_width, live_bytes_per_elem) + acc_regs,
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

    /// Reads retained slot `i` (`0..lines_per_unit`) by reference during Pass 2's unrolled walk.
    pub fn get(&self, #[comptime] index: usize) -> &T {
        self.slots.index(index)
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
