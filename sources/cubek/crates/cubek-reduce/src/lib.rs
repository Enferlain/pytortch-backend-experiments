//! Reductions on CubeCL's tile stack: a tensor of any rank reduced along one dimension by a sum,
//! product, mean, extremum, logical flag, or top-k, writing values, indices, or both.
//!
//! # Entry points
//!
//! - [`Reduce`]: top-level reduction facade configured with a [`ReduceStrategy`] (heuristic or a
//!   pinned [`ReduceKernel`]) and optional caller-owned [`ReduceWorkspace`].
//! - [`ReduceTensors`]: validated tensor operands (buffer or unbound fused-input geometry) shared
//!   across direct execution and autotuning.
//! - [`ReduceCandidate`]: one routine setting exposed for external autotuners, keyed by
//!   [`ReduceKey`].
//! - [`ReducePrepared`]: launch configuration and analytical performance estimate prepared by a
//!   [`ReduceCandidate`] for a [`ReduceKey`].
//! - Under the `benchmarks` feature, `eval::benchmarks::ReduceCategory` exposes the benchmark
//!   catalogue and reference verifier.

pub mod compose;
mod error;
pub mod kernels;

#[cfg(feature = "benchmarks")]
pub mod eval;

#[cfg(all(not(feature = "benchmarks"), test))]
mod eval;

pub use cubek_microkernel::reduce::ReduceOperation;
pub use error::{PrepareLaunchError, ReduceError};
pub use kernels::{
    Reduce, ReduceCandidate, ReduceElements, ReduceKernel, ReduceKey, ReduceOutputMode,
    ReducePrepared, ReduceStrategy, ReduceTensors, ReduceWorkspace, ReduceWorkspaceBytes,
    UNBOUND_LINES_NARROWER,
};
