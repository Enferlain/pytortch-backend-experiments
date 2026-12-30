//! Bridge integration for `cubek-scan`: parses Inductor scan descriptors,
//! replays recorded prologue / pure `combine_fn` / epilogue SSA DAGs over
//! [`cubek_scan::ScanProgram`], and launches `SingleCube`, `SplitDecoupledLookback`,
//! or `MultiPass` kernels.

mod program;
mod spec;

pub use program::{
    RecordedScanArgLaunch, RecordedScanProgram, RecordedScanTuple, RecordedScanTupleExpand,
};
pub use spec::ParsedScan;
pub(crate) use spec::validate_buffer_ownership;
