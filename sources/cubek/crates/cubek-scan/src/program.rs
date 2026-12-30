use cubecl::prelude::*;

/// Pluggable associative scan program for `cubek-scan`.
///
/// Implementors define the tuple state (`Item`, supporting `K in 1..=4`
/// heterogeneous scalar components), optional prologue-to-epilogue carried
/// register state (`Carry`), pure associative left-to-right `combine`, and
/// prologue/epilogue IO. `cubek-scan` owns all cooperative plane/cube
/// scheduling, shared-memory prefix passes, inter-tile barriers, dynamic
/// logical tile assignment, and release/acquire lookback synchronization.
#[cube]
pub trait ScanProgram: Send + core::marker::Sync + 'static {
    type Arg: LaunchArg;
    type Item: CubeType<ExpandType: Assign + Clone> + Clone;
    type Carry: CubeType<ExpandType: Assign + Clone> + Clone;

    /// Placeholder value for out-of-bounds / invalid lanes (never mixed into valid data).
    fn zero_item(arg: &mut Self::Arg) -> Self::Item;

    /// Placeholder carry value for out-of-bounds lanes.
    fn zero_carry(arg: &mut Self::Arg) -> Self::Carry;

    /// Loads inputs and evaluates any fused prologue at valid coordinate `(row, col)`.
    fn load_prologue(arg: &mut Self::Arg, row: usize, col: usize) -> (Self::Item, Self::Carry);

    /// Pure associative binary combine strictly in left-to-right order (`lhs` precedes `rhs`).
    fn combine(arg: &mut Self::Arg, lhs: Self::Item, rhs: Self::Item) -> Self::Item;

    /// Selects `if_true` when `cond` else `if_false`.
    fn select_item(
        arg: &mut Self::Arg,
        cond: bool,
        if_true: Self::Item,
        if_false: Self::Item,
    ) -> Self::Item;

    /// Unconditional intra-plane shuffle-up of every component of `item` by `delta` lanes.
    fn shuffle_up(arg: &mut Self::Arg, item: Self::Item, delta: u32) -> Self::Item;

    /// Packs `item` into `item_u32_words` contiguous `u32` slots starting at `smem[base]`.
    fn write_shared(arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize, item: Self::Item);

    /// Unpacks `item` from `item_u32_words` contiguous `u32` slots starting at `smem[base]`.
    fn read_shared(arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize) -> Self::Item;

    /// Packs a unary (`K == 1`) item into `u64` bits for `SplitScan` / `MultiPass` workspace transport.
    /// For `<= 32-bit` items, bits must occupy the low 32 bits.
    fn pack_u64(arg: &mut Self::Arg, item: Self::Item) -> u64;

    /// Unpacks a unary (`K == 1`) item from `u64` bits read from the workspace.
    fn unpack_u64(arg: &mut Self::Arg, bits: u64) -> Self::Item;

    /// Evaluates any fused epilogue and stores outputs at valid coordinate `(row, col)`.
    fn store_epilogue(
        arg: &mut Self::Arg,
        row: usize,
        col: usize,
        scanned: Self::Item,
        carry: Self::Carry,
    );
}

/// Strictly left-to-right optional-validity combine helper (`combine_opt`).
///
/// Guarantees that invalid / out-of-bounds lanes never poison valid elements,
/// regardless of whether the combine op has an algebraic identity (e.g. `max`,
/// `min`, `logcumsumexp`, non-commutative affine transforms).
#[cube]
pub fn combine_opt<P: ScanProgram>(
    arg: &mut P::Arg,
    va: bool,
    a: P::Item,
    vb: bool,
    b: P::Item,
) -> (bool, P::Item) {
    let mut out_valid = false;
    let mut out_item = a.clone();
    if va && vb {
        out_valid = true;
        out_item = P::combine(arg, a, b.clone());
    } else if va {
        out_valid = true;
    } else if vb {
        out_valid = true;
        out_item = b;
    }
    (out_valid, out_item)
}

/// Shuffles a `u64` across the plane by splitting into two `u32` halves so it works
/// uniformly across all backends (CUDA, HIP, Metal/wgpu).
#[cube]
pub fn plane_shuffle_up_u64(value: u64, delta: u32) -> u64 {
    let lo = (value & 0xFFFF_FFFFu64) as u32;
    let hi = (value >> 32u64) as u32;
    let slo = plane_shuffle_up(lo, delta);
    let shi = plane_shuffle_up(hi, delta);
    ((shi as u64) << 32u64) | (slo as u64)
}

/// Built-in unary `f32` inclusive sum program (for standalone `cubek-scan` usage and tests).
#[derive(CubeType, CubeLaunch)]
pub struct UnaryF32ScanArg {
    pub input: &'static [f32],
    pub output: &'static mut [f32],
    pub scan_extent: usize,
}

pub struct AddF32Scan;

#[cube]
impl ScanProgram for AddF32Scan {
    type Arg = UnaryF32ScanArg;
    type Item = f32;
    type Carry = u32;

    fn zero_item(_arg: &mut Self::Arg) -> f32 {
        0.0f32
    }

    fn zero_carry(_arg: &mut Self::Arg) -> u32 {
        0u32
    }

    fn load_prologue(arg: &mut Self::Arg, row: usize, col: usize) -> (f32, u32) {
        (arg.input[row * arg.scan_extent + col], 0u32)
    }

    fn combine(_arg: &mut Self::Arg, lhs: f32, rhs: f32) -> f32 {
        lhs + rhs
    }

    fn select_item(_arg: &mut Self::Arg, cond: bool, if_true: f32, if_false: f32) -> f32 {
        if cond { if_true } else { if_false }
    }

    fn shuffle_up(_arg: &mut Self::Arg, item: f32, delta: u32) -> f32 {
        plane_shuffle_up(item, delta)
    }

    fn write_shared(_arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize, item: f32) {
        smem[base] = u32::reinterpret(item);
    }

    fn read_shared(_arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize) -> f32 {
        f32::reinterpret(smem[base])
    }

    fn pack_u64(_arg: &mut Self::Arg, item: f32) -> u64 {
        let bits = u32::reinterpret(item);
        bits as u64
    }

    fn unpack_u64(_arg: &mut Self::Arg, bits: u64) -> f32 {
        let lo = bits as u32;
        f32::reinterpret(lo)
    }

    fn store_epilogue(arg: &mut Self::Arg, row: usize, col: usize, scanned: f32, _carry: u32) {
        arg.output[row * arg.scan_extent + col] = scanned;
    }
}

/// Built-in unary `u64` inclusive sum program (exercises 64-bit release/acquire `Split64`).
#[derive(CubeType, CubeLaunch)]
pub struct UnaryU64ScanArg {
    pub input: &'static [u64],
    pub output: &'static mut [u64],
    pub scan_extent: usize,
}

pub struct AddU64Scan;

#[cube]
impl ScanProgram for AddU64Scan {
    type Arg = UnaryU64ScanArg;
    type Item = u64;
    type Carry = u32;

    fn zero_item(_arg: &mut Self::Arg) -> u64 {
        0u64
    }

    fn zero_carry(_arg: &mut Self::Arg) -> u32 {
        0u32
    }

    fn load_prologue(arg: &mut Self::Arg, row: usize, col: usize) -> (u64, u32) {
        (arg.input[row * arg.scan_extent + col], 0u32)
    }

    fn combine(_arg: &mut Self::Arg, lhs: u64, rhs: u64) -> u64 {
        lhs + rhs
    }

    fn select_item(_arg: &mut Self::Arg, cond: bool, if_true: u64, if_false: u64) -> u64 {
        if cond { if_true } else { if_false }
    }

    fn shuffle_up(_arg: &mut Self::Arg, item: u64, delta: u32) -> u64 {
        plane_shuffle_up_u64(item, delta)
    }

    fn write_shared(_arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize, item: u64) {
        smem[base] = (item & 0xFFFF_FFFFu64) as u32;
        smem[base + 1] = (item >> 32u64) as u32;
    }

    fn read_shared(_arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize) -> u64 {
        let lo = smem[base] as u64;
        let hi = smem[base + 1] as u64;
        (hi << 32u64) | lo
    }

    fn pack_u64(_arg: &mut Self::Arg, item: u64) -> u64 {
        item
    }

    fn unpack_u64(_arg: &mut Self::Arg, bits: u64) -> u64 {
        bits
    }

    fn store_epilogue(arg: &mut Self::Arg, row: usize, col: usize, scanned: u64, _carry: u32) {
        arg.output[row * arg.scan_extent + col] = scanned;
    }
}

/// Built-in non-commutative 2-tuple affine scan `(a1, b1) o (a2, b2) = (a2 * a1, a2 * b1 + b2)`
/// (in `u32` modular arithmetic) used to verify strictly ordered 4-level prefix composition (F03).
#[derive(CubeType, CubeLaunch)]
pub struct AffineU32ScanArg {
    pub in_a: &'static [u32],
    pub in_b: &'static [u32],
    pub out_a: &'static mut [u32],
    pub out_b: &'static mut [u32],
    pub scan_extent: usize,
}

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone))]
pub struct AffinePair {
    pub a: u32,
    pub b: u32,
}

pub struct NonCommutativeAffineU32Scan;

#[cube]
impl ScanProgram for NonCommutativeAffineU32Scan {
    type Arg = AffineU32ScanArg;
    type Item = AffinePair;
    type Carry = u32;

    fn zero_item(_arg: &mut Self::Arg) -> AffinePair {
        AffinePair { a: 1u32, b: 0u32 }
    }

    fn zero_carry(_arg: &mut Self::Arg) -> u32 {
        0u32
    }

    fn load_prologue(arg: &mut Self::Arg, row: usize, col: usize) -> (AffinePair, u32) {
        let idx = row * arg.scan_extent + col;
        (
            AffinePair {
                a: arg.in_a[idx],
                b: arg.in_b[idx],
            },
            0u32,
        )
    }

    fn combine(_arg: &mut Self::Arg, lhs: AffinePair, rhs: AffinePair) -> AffinePair {
        // Applying lhs first, then rhs: f_rhs(f_lhs(x)) = rhs.a * (lhs.a * x + lhs.b) + rhs.b
        AffinePair {
            a: rhs.a * lhs.a,
            b: rhs.a * lhs.b + rhs.b,
        }
    }

    fn select_item(
        _arg: &mut Self::Arg,
        cond: bool,
        if_true: AffinePair,
        if_false: AffinePair,
    ) -> AffinePair {
        AffinePair {
            a: if cond { if_true.a } else { if_false.a },
            b: if cond { if_true.b } else { if_false.b },
        }
    }

    fn shuffle_up(_arg: &mut Self::Arg, item: AffinePair, delta: u32) -> AffinePair {
        AffinePair {
            a: plane_shuffle_up(item.a, delta),
            b: plane_shuffle_up(item.b, delta),
        }
    }

    fn write_shared(_arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize, item: AffinePair) {
        smem[base] = item.a;
        smem[base + 1] = item.b;
    }

    fn read_shared(_arg: &mut Self::Arg, smem: &mut Shared<[u32]>, base: usize) -> AffinePair {
        AffinePair {
            a: smem[base],
            b: smem[base + 1],
        }
    }

    fn pack_u64(_arg: &mut Self::Arg, item: AffinePair) -> u64 {
        ((item.b as u64) << 32u64) | (item.a as u64)
    }

    fn unpack_u64(_arg: &mut Self::Arg, bits: u64) -> AffinePair {
        AffinePair {
            a: (bits & 0xFFFF_FFFFu64) as u32,
            b: (bits >> 32u64) as u32,
        }
    }

    fn store_epilogue(
        arg: &mut Self::Arg,
        row: usize,
        col: usize,
        scanned: AffinePair,
        _carry: u32,
    ) {
        let idx = row * arg.scan_extent + col;
        arg.out_a[idx] = scanned.a;
        arg.out_b[idx] = scanned.b;
    }
}
