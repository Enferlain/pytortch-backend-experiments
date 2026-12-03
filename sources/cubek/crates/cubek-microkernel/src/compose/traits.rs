//! Stage-hook traits and held-slot type families for composed reductions.

use core::marker::PhantomData;
use cubecl::{self as cubecl, CubeType, CubeTypeMut, cube, prelude::*};

/// Family of per-line register-held live values parameterized by vector line width `N`.
///
/// Mirrors [`ReduceCarrierFamily`](crate::reduce::ReduceCarrierFamily): callers specify the
/// family type once at kernel launch without fixing `N: Size` in Rust's type system.
///
/// Built-in families cover single-vector ([`VectorHeldFamily`]), dual-vector
/// ([`VectorPairHeldFamily`]), and empty ([`NoHeldFamily`]) live sets; dynamic IR bridges
/// (such as `cubecl_torch`) can provide a custom `CubeType` whose expand type holds an
/// arbitrary heterogeneous list of SSA values.
pub trait HeldLineFamily: Send + core::marker::Sync + 'static {
    /// Per-line held value carried in registers from Stage 0 to Stage 1.
    type Line<N: Size>: CubeType<ExpandType: Assign>;
}

/// Single-vector held slot (`Vector<E, N>`).
pub struct VectorHeldFamily<E: Numeric>(PhantomData<E>);

impl<E: Numeric> HeldLineFamily for VectorHeldFamily<E> {
    type Line<N: Size> = Vector<E, N>;
}

/// Two heterogeneous vector slots held together per line (`(Vector<E0, N>, Vector<E1, N>)`).
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
pub struct HeldPair<E0: Numeric, E1: Numeric, N: Size> {
    pub first: Vector<E0, N>,
    pub second: Vector<E1, N>,
}

#[cube]
impl<E0: Numeric, E1: Numeric, N: Size> HeldPair<E0, E1, N> {
    pub fn new(first: Vector<E0, N>, second: Vector<E1, N>) -> Self {
        HeldPair::<E0, E1, N> { first, second }
    }
}

/// Dual-vector held slot family ([`HeldPair<E0, E1, N>`]).
pub struct VectorPairHeldFamily<E0: Numeric, E1: Numeric>(PhantomData<(E0, E1)>);

impl<E0: Numeric, E1: Numeric> HeldLineFamily for VectorPairHeldFamily<E0, E1> {
    type Line<N: Size> = HeldPair<E0, E1, N>;
}

/// Empty held slot family for bodies with no cross-stage per-element live values (or pure
/// streaming callers).
pub struct NoHeldFamily;

impl HeldLineFamily for NoHeldFamily {
    type Line<N: Size> = u32;
}

/// Output of [`ComposeStage0::eval_held`]: one vector line fed into the reduction carrier
/// alongside the per-line live values retained in [`HeldRow`](crate::compose::HeldRow).
#[derive(CubeType)]
pub struct Stage0Output<Acc: Numeric, N: Size, H: CubeType> {
    pub reduced: Vector<Acc, N>,
    pub held: H,
}

#[cube]
impl<Acc: Numeric, N: Size, H: CubeType> Stage0Output<Acc, N, H> {
    pub fn new(reduced: Vector<Acc, N>, held: H) -> Self {
        Stage0Output::<Acc, N, H> { reduced, held }
    }
}

/// Producer stage (`PerElement(0)`): evaluates reduction inputs and optional cross-stage live
/// values for one logical `(row, line)` coordinate.
#[cube]
pub trait ComposeStage0: Send + core::marker::Sync + 'static {
    type Arg: LaunchArg;
    type Held: HeldLineFamily;

    /// Neutral held value used only for out-of-bounds tail slots when `lines_per_row` is not an
    /// exact multiple of the row's owning units.
    fn empty_held<N: Size>(arg: &Self::Arg) -> <Self::Held as HeldLineFamily>::Line<N>;

    /// Evaluate Stage 0 at `(row, line)` in register-held mode, returning both the vector line
    /// to accumulate into the reduction and the per-line live values to retain for Stage 1.
    fn eval_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Stage0Output<Acc, N, <Self::Held as HeldLineFamily>::Line<N>>;

    /// Evaluate Stage 0 at `(row, line)` in streaming mode, returning only the reduction input
    /// vector line without constructing held live slots.
    fn eval_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Vector<Acc, N>;
}

/// Outer stage (`PerOuter(0)`): runs once on the row leader after the cooperative reduction
/// barrier, executing any outer-scope stores and populating `outer_live` with 32-bit words
/// broadcast to all units owning the row before Stage 1.
#[cube]
pub trait ComposeOuterStage: Send + core::marker::Sync + 'static {
    type Arg: LaunchArg;

    /// Evaluate the outer stage for `row` given the reduced scalar `reduced`, storing any
    /// per-outer outputs and writing `outer_live_words` 32-bit words into `outer_live`.
    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced: Acc,
        outer_live: &mut Sequence<u32>,
    );
}

/// Consumer stage (`PerElement(1)`): evaluates per-element consumers and writes all
/// reduction-scope stores for one logical `(row, line)` coordinate.
#[cube]
pub trait ComposeStage1: Send + core::marker::Sync + 'static {
    type Arg: LaunchArg;
    type Held: HeldLineFamily;

    /// Evaluate Stage 1 at `(row, line)` in register-held mode, consuming the retained live
    /// slot `held` and broadcast `outer_live` words.
    fn eval_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &<Self::Held as HeldLineFamily>::Line<N>,
        outer_live: &Sequence<u32>,
    );

    /// Evaluate Stage 1 at `(row, line)` in streaming mode, reloading or recomputing any
    /// needed Stage-0 values alongside `outer_live`.
    fn eval_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_live: &Sequence<u32>,
    );
}
