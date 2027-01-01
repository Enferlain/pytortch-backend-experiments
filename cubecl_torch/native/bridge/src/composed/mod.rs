//! Generic composed-reduction lowering over `cubek-reduce::compose`.
//!
//! Architecture intentionally separates two layers:
//! 1. **Layer 1 — Semantic Stage-DAG & Liveness ([`SemanticStageDag`])**: pure
//!    dataflow analysis over Inductor schema-3 SSA ops inferring `Outer` vs
//!    `Element` domains, topological reduction barrier depths, region partitions
//!    (`PerElement`, `Barrier`, `PerOuter`), and exact semantic cross-stage live
//!    cuts (`ElementLive`, `OuterLive`) with defining sub-DAGs. Contains zero
//!    physical retention or kernel-mapping choices.
//! 2. **Layer 2 — Transitional Physical Retention Policy ([`RetentionPlan`])**:
//!    consumes `&SemanticStageDag` purely as read-only semantic input and
//!    decides how each semantic live value is realized in `HeldRow` mode
//!    (`Retain`, `RetainNarrowed`, `Reload`, `Recompute`) versus `Streaming`
//!    mode, producing minimal dead-op-free op slices per stage. These bridge-local
//!    heuristics are intentionally transitional physical policy kept behind a
//!    strict boundary from [`SemanticStageDag`] so CubeK can later own alternative
//!    retention, reloading, and recomputation strategies without touching
//!    semantic analysis.
//!
//! Reuses [`crate::fusion`] (`RecordedBuffer`, `build_array_table`,
//! `int64`, `to_int64`) and [`cubecl_torch_compiler::replay`] for multi-stage IR
//! emission over CubeK's [`cubek_reduce::compose::ComposeProgram`] and
//! [`cubek_reduce::compose::HeldLineFamily`] extension traits.

mod dag;
mod launch;
mod program;
mod retention;
mod semantic;
#[cfg(test)]
mod tests;

pub(crate) type Error = Box<dyn std::error::Error>;

/// Maximum 32-bit words allowed in the persistent `outer_words` broadcast cut across all barriers.
pub const MAX_OUTER_LIVE_WORDS: usize = 24;

pub use launch::{
    PreparedComposedReduce, build_program_spec, launch_with_aligns, prepare_with_aligns,
};
pub use program::{ProgramSpec, RecordedComposeProgram};
pub use semantic::{ComposedBody, ComposedSemantic, parse_layout_parts};
