//! Bridge integration for `cubek-sort`: parses Inductor sort descriptors,
//! replays recorded prologue / epilogue SSA DAGs and exact `triton_helpers.sort_with_index`
//! comparators over [`cubek_sort::SortProgram`].

mod program;
mod spec;

pub use program::{RecordedSortArgLaunch, RecordedSortProgram};
pub use spec::ParsedSort;
