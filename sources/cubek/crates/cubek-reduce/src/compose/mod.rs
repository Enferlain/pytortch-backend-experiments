//! Composed reductions on CubeK's tile stack: multi-barrier reduction stages combined with
//! per-element producer/consumer stages and optional per-outer stores.
//!
//! Exposes [`ComposeRoutineProblem`], opaque [`ComposeCandidate`] enumeration (`HeldRow` and
//! `Streaming` realizations across `Unit`, `CubeGroups`, `Plane`, and `Cube` cooperative row
//! ownership), [`ComposePrepared`] (with `PartialEq` deduplication of identical compilations),
//! `KernelEstimate` cost estimation, and zero-tuning [`ComposeCandidate::select_by_rule`].

mod candidate;
mod kernels;
mod prepared;
mod problem;
mod select;

pub use candidate::*;
pub use cubek_microkernel::compose::{
    BarrierSpec, ComposeHeldShape, ComposeProgram, ComposeSpec, ComposeWorkItem, GroupReduce,
    HeldLineFamily, HeldPair, HeldRow, HeldSlotSpec, NoHeldFamily, ReduceItemKind, ReduceItemSpec,
    RetentionSummary, VectorHeldFamily, VectorPairHeldFamily,
};
pub use prepared::*;
pub use problem::*;
