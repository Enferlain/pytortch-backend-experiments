//! Persistent cooperative `(value, index)` bitonic merge-sort kernels for CubeCL / CubeK.
//!
//! Parameterized by hardware plane width `W` (`plane_dim`) and power-of-two contiguous
//! blocked per-thread ownership `E = P / cube_dim_x` (`pos(tid, e) = tid * E + e`, F04):
//! - `stride < E`: register-local compare-exchange (zero shuffles, zero shared memory, zero barriers).
//! - `E <= stride < E * W`: intra-plane `plane_shuffle_xor` exchange (zero shared memory, zero barriers).
//! - `stride >= E * W`: warp-uniform half-active cross-plane shared-memory exchange.
//!
//! Implements exact pinned Inductor/PyTorch comparator semantics (`triton_helpers.sort_with_index`):
//! valid-mask padding to end regardless of `descending`, NaN-highest (last ascending, first
//! descending), `stable` ascending-index tie-breaking (including multiple NaNs and `-0.0`/`+0.0`),
//! and bitwise swaps preserving NaN payloads and `-0.0` sign bits.

mod kernels;
mod launch;
mod problem;
mod program;

pub use kernels::*;
pub use launch::*;
pub use problem::*;
pub use program::*;
