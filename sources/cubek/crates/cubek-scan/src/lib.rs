//! Cooperative GPU inclusive scan kernels for CubeCL / CubeK.
//!
//! Provides three execution realizations selected deterministically from hardware
//! capabilities and problem geometry:
//! - [`ScanMode::SingleCube`]: Single-cube cooperative inclusive scan supporting
//!   heterogeneous `K in 1..=4` tuple states, arbitrary pure associative combine
//!   programs, explicit four-stage ordered prefix composition (`prev_tile_carry`
//!   -> `preceding_plane_prefix` -> `preceding_thread_excl_prefix` -> `local[e]`),
//!   inter-tile shared-memory reuse barriers, and fused prologue/epilogue replay.
//! - [`ScanMode::SplitDecoupledLookback`]: Forward-progress-safe single-pass
//!   multi-block decoupled-lookback `SplitScan` (`K == 1`) using dynamic logical
//!   tile assignment (`atomicAdd(&tile_counter[row], 1u)`), single-word packed
//!   `<=32b` atomics, and device-scoped release/acquire 3-word `64b` status
//!   descriptors (gated to targets with verified device-scoped release/acquire
//!   atomics and resident CTA forward progress).
//! - [`ScanMode::MultiPass`]: Deadlock-free three-pass block-reduce ->
//!   block-scan -> block-apply fallback for targets lacking decoupled-lookback
//!   guarantees.

mod kernels;
mod launch;
mod problem;
mod program;

pub use kernels::*;
pub use launch::*;
pub use problem::*;
pub use program::*;
