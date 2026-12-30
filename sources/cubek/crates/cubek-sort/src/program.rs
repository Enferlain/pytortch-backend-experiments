#![allow(clippy::type_complexity)]

use cubecl::prelude::*;

/// Programmable hook trait driving `cubek-sort` persistent bitonic `(value, index)` kernels.
///
/// Values and indices are carried through bitonic exchanges as raw `u32` bit-patterns
/// (`1` or `2` words each) so all swaps are strictly bitwise (preserving exact floating-point
/// NaN payloads and `-0.0` sign bits) and register/shuffle/shared-memory storage stays
/// uniform across all dtypes (`bool`, `i8`/`u8`, `i16`, `f16`/`bf16`, `i32`/`f32`, `i64`/`f64`).
#[cube]
pub trait SortProgram: Send + Sync + 'static {
    /// Launch argument bundling tensor handles and any runtime scalars.
    type Arg: LaunchArg;
    /// Optional per-element carry values live from prologue into epilogue.
    type Carry: CubeType<ExpandType: Assign + Clone> + Clone;

    /// Returns a dummy zero carry for out-of-bounds lanes.
    fn zero_carry(arg: &mut Self::Arg) -> Self::Carry;

    /// Runs the fused prologue for `(row, col)` and returns packed raw bits
    /// `(val_lo, val_hi, idx_lo, idx_hi, carry)`.
    /// Unused high words (when `val_words == 1` or `idx_words == 1`) are `0u32`.
    #[allow(clippy::type_complexity)]
    fn load_prologue(
        arg: &mut Self::Arg,
        row: usize,
        col: usize,
    ) -> (u32, u32, u32, u32, Self::Carry);

    /// Runs the fused epilogue/store for sorted output `(val_lo, val_hi, idx_lo, idx_hi)`
    /// at `(row, col)`.
    fn store_epilogue(
        arg: &mut Self::Arg,
        row: usize,
        col: usize,
        val_lo: u32,
        val_hi: u32,
        idx_lo: u32,
        idx_hi: u32,
        carry: Self::Carry,
    );

    /// Exact comparator returning `true` iff valid `left` should come AFTER valid `right`
    /// in the final desired global order, matching `triton_helpers.sort_with_index`:
    /// - `descending == false`: `left > right`, NaN-highest (`left_nan && !right_nan`).
    /// - `descending == true`: `left < right`, NaN-highest (`right_nan && !left_nan`).
    /// - `stable == true`: tie-break (`left == right` or both NaN) by `left_idx > right_idx`.
    fn compare_after(
        arg: &mut Self::Arg,
        left_val_lo: u32,
        left_val_hi: u32,
        left_idx_lo: u32,
        left_idx_hi: u32,
        right_val_lo: u32,
        right_val_hi: u32,
        right_idx_lo: u32,
        right_idx_hi: u32,
        #[comptime] stable: bool,
        #[comptime] descending: bool,
    ) -> bool;
}

/// Built-in `f32` value + `i32` index sort program for standalone `cubek-sort` use & tests.
#[derive(CubeType, CubeLaunch)]
pub struct F32I32SortArg {
    pub input: &'static [f32],
    pub out_vals: &'static mut [f32],
    pub out_idxs: &'static mut [i32],
    pub row_stride: usize,
}

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone))]
pub struct EmptySortCarry {
    pub _dummy: u32,
}

pub struct F32I32Sort;

#[cube]
impl SortProgram for F32I32Sort {
    type Arg = F32I32SortArg;
    type Carry = EmptySortCarry;

    fn zero_carry(_arg: &mut Self::Arg) -> Self::Carry {
        EmptySortCarry { _dummy: 0u32 }
    }

    fn load_prologue(
        arg: &mut Self::Arg,
        row: usize,
        col: usize,
    ) -> (u32, u32, u32, u32, Self::Carry) {
        let v = arg.input[row * arg.row_stride + col];
        let v_bits = u32::reinterpret(v);
        let idx_bits = col as u32;
        (
            v_bits,
            0u32,
            idx_bits,
            0u32,
            EmptySortCarry { _dummy: 0u32 },
        )
    }

    fn store_epilogue(
        arg: &mut Self::Arg,
        row: usize,
        col: usize,
        val_lo: u32,
        _val_hi: u32,
        idx_lo: u32,
        _idx_hi: u32,
        _carry: Self::Carry,
    ) {
        let pos = row * arg.row_stride + col;
        arg.out_vals[pos] = f32::reinterpret(val_lo);
        arg.out_idxs[pos] = i32::reinterpret(idx_lo);
    }

    fn compare_after(
        _arg: &mut Self::Arg,
        left_val_lo: u32,
        _left_val_hi: u32,
        left_idx_lo: u32,
        _left_idx_hi: u32,
        right_val_lo: u32,
        _right_val_hi: u32,
        right_idx_lo: u32,
        _right_idx_hi: u32,
        #[comptime] stable: bool,
        #[comptime] descending: bool,
    ) -> bool {
        let lv = f32::reinterpret(left_val_lo);
        let rv = f32::reinterpret(right_val_lo);
        let li = i32::reinterpret(left_idx_lo);
        let ri = i32::reinterpret(right_idx_lo);
        let l_nan = lv.is_nan();
        let r_nan = rv.is_nan();
        let mut cond = if comptime!(descending) {
            if comptime!(stable) {
                (lv < rv) || (r_nan && !l_nan)
            } else {
                (lv < rv) || r_nan
            }
        } else if comptime!(stable) {
            (lv > rv) || (l_nan && !r_nan)
        } else {
            (lv > rv) || l_nan
        };
        if comptime!(stable) {
            let eq = (lv == rv) || (l_nan && r_nan);
            cond = cond || (eq && (li > ri));
        }
        cond
    }
}
