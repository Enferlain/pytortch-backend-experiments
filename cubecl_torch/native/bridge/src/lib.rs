//! The runtime bridge: a C interface over CubeCL's CUDA client and CubeK, for
//! `cubecl_torch/runtime/bridge.py`.
//!
//! Every call runs on memory the caller owns and on a stream the caller owns,
//! and has reached that stream when it returns: each device's client uses the
//! calling-thread transport, chosen before the client exists. Memory is
//! borrowed for the call: the handle registered for an address stays as a
//! mapping for later calls, but nothing refers to the memory between calls,
//! and keeping it alive on the GPU is the caller's (PyTorch's
//! `record_stream`). CubeCL's own device memory for a stream comes from the
//! allocator the caller installs.
//!
//! Every function returns 0 on success and nonzero on failure, with the
//! reason in [`bridge_last_error`]; none panics across the boundary, and none
//! changes the calling thread's current CUDA context (PyTorch's current
//! device), as a PyTorch operator does not.

mod cache;
mod composed;
mod composed_ffi;
mod conv;
mod conv_ffi;
mod device;
mod epilogue;
mod ffi;
mod fused;
mod fusion;
mod matmul;
mod matmul_ffi;
mod prepared_ffi;
mod reduce_ffi;
mod scan;
mod scan_ffi;
mod sort;
mod sort_ffi;
#[cfg(test)]
mod tests;

pub use cache::MAX_PREPARED_HANDLES;
pub use composed_ffi::{
    bridge_composed_reduce_candidates, bridge_composed_reduce_launch, bridge_composed_reduce_select,
};
pub use conv_ffi::{
    bridge_conv_candidates, bridge_launch_prepared_conv, bridge_prepare_conv,
    bridge_prepare_fused_conv,
};
pub use device::{bridge_init, bridge_set_allocator, bridge_set_observer};
pub use ffi::{
    AllocateFn, BRIDGE_ERR_STALE_HANDLE, CompiledFn, FreeFn, bridge_free_string, bridge_last_error,
};
pub use matmul_ffi::{
    bridge_launch_prepared_matmul, bridge_matmul_candidates, bridge_prepare_fused_matmul,
    bridge_prepare_matmul,
};
pub use prepared_ffi::{
    bridge_launch_prepared, bridge_prepare_composed_reduce, bridge_prepare_fused_reduce,
    bridge_prepare_reduce, bridge_prepared_count, bridge_release_prepared,
};
pub use reduce_ffi::{
    bridge_fused_reduce, bridge_fused_reduce_candidates, bridge_reduce_candidates,
    bridge_reduce_launch, bridge_test_add_one,
};
pub use scan_ffi::{
    bridge_launch_prepared_scan, bridge_prepare_scan, bridge_scan_launch,
    bridge_scan_workspace_words,
};
pub use sort_ffi::{
    bridge_launch_prepared_sort, bridge_prepare_sort, bridge_sort_check, bridge_sort_launch,
};
