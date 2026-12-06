//! Generic composed-reduction microkernel building blocks.
//!
//! Combines `cubek-reduce`'s balanced pairwise/shuffle reduction primitives
//! ([`Accumulable::across_row`](crate::reduce::Accumulable::across_row),
//! [`Monoid`](cubecl::tile::Monoid)) with generalized per-unit register retention
//! ([`HeldRow`]) and cooperative row ownership (`Unit`, `CubeGroups`, `Plane`, `Cube`)
//! across both register-held (`HeldRow`) and re-read (`Streaming`) execution modes.
//!
//! Callers implement the barrier-indexed [`ComposeProgram`] trait paired with a
//! [`ComposeSpec`] (`K >= 1` barriers, `M_k >= 1` reductions per barrier, optional final
//! `PerElement(K)` stage) and a [`HeldLineFamily`] for cross-barrier live values (with
//! in-place dead-slot reuse).

mod held;
mod ownership;
mod traits;

pub use held::*;
pub use ownership::*;
pub use traits::*;
