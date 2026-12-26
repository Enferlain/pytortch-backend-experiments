//! The semantic op layer shared by every schema: index expressions, op
//! validation, and scalar replay into CubeCL IR.

mod emit;
#[cfg(test)]
mod tests;
mod validate;

pub(crate) type Error = Box<dyn std::error::Error>;
// A descriptor-size sanity bound, not a kernel limit (eager CUDA OffsetCalculator MAX_DIMS).
pub(crate) const MAX_RANK: usize = 25;
/// Buffers a kernel may declare, inputs and outputs together.
pub(crate) const MAX_BUFFERS: usize = 16;

pub(crate) use emit::{
    emit, emit_predicate_with, emit_with, index, index_abs, validate_access, wrapping,
};
pub(crate) use validate::{
    Emitter, Validator, check_buffers, check_index, dtype, validate_description, validate_ops,
    validate_ops_no_fp8,
};
