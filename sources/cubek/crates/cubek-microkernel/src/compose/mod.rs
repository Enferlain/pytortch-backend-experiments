//! Generic composed-reduction microkernel building blocks.
//!
//! Combines `cubek-reduce`'s balanced pairwise/shuffle reduction primitives
//! ([`Accumulable::across_row`](crate::reduce::Accumulable::across_row),
//! [`Monoid`](cubecl::tile::Monoid)) with generalized per-unit register retention
//! ([`HeldRow`]) and cooperative row ownership (`Unit`, `CubeGroups`, `Plane`, `Cube`)
//! across both register-held (`HeldRow`) and re-read (`Streaming`) execution modes.
//!
//! Unlike `rms_norm`, nothing here is tied to a specific formula, element type,
//! or single-input shape: callers supply three stage hooks
//! ([`ComposeStage0`], [`ComposeOuterStage`], [`ComposeStage1`]) and a
//! [`HeldLineFamily`] for whatever live values cross the reduction barrier.

mod held;
mod ownership;
mod traits;

pub use held::*;
pub use ownership::*;
pub use traits::*;
