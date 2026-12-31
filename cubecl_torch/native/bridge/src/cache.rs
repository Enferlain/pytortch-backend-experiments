//! Per-device bounded prepared-handle table and composed physical launcher cache.

use crate::composed;
use crate::conv;
use crate::fused;
use crate::matmul;
use crate::scan;
use crate::sort;
use cubecl::FpCompilation;
use cubecl::ir::ElemType;
use cubek_reduce::compose::{ComposeBlueprint, PreparedComposeLaunch};
use cubek_reduce::kernels::PreparedReduceLaunch;
use cubek_scan::ScanBlueprint;
use cubek_sort::SortBlueprint;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Maximum prepared-launch entries retained per device in the bridge handle
/// table before bounded FIFO eviction.
pub const MAX_PREPARED_HANDLES: usize = 1024;

/// Maximum dynamic composed physical launchers retained per device for exact
/// `(ComposeBlueprint, ProgramSpec, fp, ...)` reuse across unseen row counts.
pub(crate) const MAX_COMPOSED_PHYSICAL_CACHE: usize = 256;

/// The most registered handles a device keeps between calls; past it a new
/// address is registered for its call only.
pub(crate) const HANDLE_CACHE: usize = 4096;

/// Prepared plain stored-buffer CubeK reduction entry.
pub(crate) struct PreparedReduceEntry {
    pub(crate) launcher: PreparedReduceLaunch,
    pub(crate) fp: FpCompilation,
    pub(crate) min_input_bytes: u64,
    pub(crate) min_out_bytes: u64,
    pub(crate) requires_workspace: bool,
}

/// Prepared fused prologue+epilogue reduction entry.
pub(crate) struct PreparedFusedEntry {
    pub(crate) prepared: fused::PreparedFusedReduce,
    pub(crate) fp: FpCompilation,
}

/// Prepared composed reduction entry.
pub(crate) struct PreparedComposedEntry {
    pub(crate) prepared: composed::PreparedComposedReduce,
    pub(crate) fp: FpCompilation,
}

/// Prepared CubeK scan entry (single-cube, decoupled-lookback SplitScan, or multi-pass).
pub(crate) struct PreparedScanEntry {
    pub(crate) parsed: Arc<scan::ParsedScan>,
    pub(crate) blueprint: ScanBlueprint,
    pub(crate) outer_numel: usize,
    pub(crate) scan_extent: usize,
    pub(crate) static_sizes: bool,
    pub(crate) fp: FpCompilation,
}

/// Prepared CubeK persistent bitonic sort entry.
pub(crate) struct PreparedSortEntry {
    pub(crate) parsed: Arc<sort::ParsedSort>,
    pub(crate) blueprint: SortBlueprint,
    pub(crate) outer_numel: usize,
    pub(crate) sort_extent: usize,
    pub(crate) static_sizes: bool,
    pub(crate) fp: FpCompilation,
}

/// Prepared CubeK standalone matmul entry on shared [`CompiledComposeLaunch`].
pub(crate) struct PreparedMatmulEntry {
    pub(crate) prepared: matmul::PreparedMatmul,
    pub(crate) fp: FpCompilation,
}

/// Prepared CubeK fused-epilogue matmul entry on shared [`CompiledComposeLaunch`].
pub(crate) struct PreparedFusedMatmulEntry {
    pub(crate) prepared: matmul::PreparedFusedMatmul,
    pub(crate) fp: FpCompilation,
}

/// Prepared CubeK standalone NHWC Conv2d entry on shared [`CompiledComposeLaunch`].
pub(crate) struct PreparedConvEntry {
    pub(crate) prepared: conv::PreparedConv,
    pub(crate) fp: FpCompilation,
}

/// Prepared CubeK fused-epilogue NHWC Conv2d entry on shared [`CompiledComposeLaunch`].
pub(crate) struct PreparedFusedConvEntry {
    pub(crate) prepared: conv::PreparedFusedConv,
    pub(crate) fp: FpCompilation,
}

/// One device-scoped prepared launch entry stored in [`PreparedTable`].
pub(crate) enum PreparedEntry {
    Reduce(PreparedReduceEntry),
    FusedReduce(Box<PreparedFusedEntry>),
    ComposedReduce(Box<PreparedComposedEntry>),
    Scan(Box<PreparedScanEntry>),
    Sort(Box<PreparedSortEntry>),
    Matmul(Box<PreparedMatmulEntry>),
    FusedMatmul(Box<PreparedFusedMatmulEntry>),
    Conv(Box<PreparedConvEntry>),
    FusedConv(Box<PreparedFusedConvEntry>),
}

/// Bounded per-device prepared handle table (`MAX_PREPARED_HANDLES`, FIFO
/// eviction, monotonic non-reused `u64` IDs, lock-free warm reads via `RwLock`).
pub(crate) struct PreparedTable {
    pub(crate) capacity: usize,
    pub(crate) entries: RwLock<HashMap<u64, Arc<PreparedEntry>>>,
    /// FIFO insertion order (always locked BEFORE `entries.write()`).
    pub(crate) order: Mutex<VecDeque<u64>>,
    pub(crate) next_id: AtomicU64,
}

impl PreparedTable {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: RwLock::new(HashMap::new()),
            order: Mutex::new(VecDeque::new()),
            next_id: AtomicU64::new(1),
        }
    }

    /// Resolves `handle_id` under a read lock only, cloning `Arc<PreparedEntry>`.
    pub(crate) fn get(&self, handle_id: u64) -> Option<Arc<PreparedEntry>> {
        if handle_id == 0 {
            return None;
        }
        self.entries
            .read()
            .expect("prepared table lock poisoned")
            .get(&handle_id)
            .cloned()
    }

    /// Inserts `entry`, evicting the oldest live entry when at `capacity`, and
    /// returns its fresh monotonic handle ID (never 0, never reused).
    pub(crate) fn insert(&self, entry: PreparedEntry) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let arc = Arc::new(entry);
        let mut evicted: Vec<Arc<PreparedEntry>> = Vec::new();
        {
            let mut order = self.order.lock().expect("prepared eviction lock poisoned");
            let mut entries = self.entries.write().expect("prepared table lock poisoned");
            while entries.len() >= self.capacity {
                match order.pop_front() {
                    Some(old_id) => {
                        if let Some(old_entry) = entries.remove(&old_id) {
                            evicted.push(old_entry);
                        }
                    }
                    None => break,
                }
            }
            entries.insert(id, arc);
            order.push_back(id);
        }
        // Drop evicted entries outside table locks.
        drop(evicted);
        id
    }

    /// Explicitly removes `handle_id` (idempotent if already absent or evicted).
    pub(crate) fn remove(&self, handle_id: u64) -> bool {
        if handle_id == 0 {
            return false;
        }
        let removed_entry = {
            let mut order = self.order.lock().expect("prepared eviction lock poisoned");
            let mut entries = self.entries.write().expect("prepared table lock poisoned");
            let entry = entries.remove(&handle_id);
            if order.len() > self.capacity.saturating_mul(2) {
                order.retain(|id| entries.contains_key(id));
            }
            entry
        };
        let was_present = removed_entry.is_some();
        drop(removed_entry);
        was_present
    }

    pub(crate) fn len(&self) -> usize {
        self.entries
            .read()
            .expect("prepared table lock poisoned")
            .len()
    }
}

/// Exact physical-compilation equivalence key for dynamic (`static_sizes == false`)
/// composed reductions, checked only AFTER CubeK's selection + `try_prepare_problem`
/// produced `blueprint` and `build_program_spec` produced `program_spec`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ComposedPhysicalKey {
    pub(crate) blueprint: ComposeBlueprint,
    pub(crate) program_spec: Arc<composed::ProgramSpec>,
    pub(crate) active_elems: Vec<(ElemType, bool)>,
    pub(crate) num_scalars: usize,
    pub(crate) has_outer_rows: bool,
    pub(crate) reduced_extent: usize,
    pub(crate) fp: FpCompilation,
    pub(crate) narrow_mask: u64,
}

/// Bounded per-device cache of dynamic (`static_sizes == false`)
/// [`PreparedComposeLaunch`] values keyed by exact [`ComposedPhysicalKey`].
pub(crate) struct ComposedPhysicalCache {
    pub(crate) capacity: usize,
    entries: RwLock<
        HashMap<ComposedPhysicalKey, PreparedComposeLaunch<composed::RecordedComposeProgram>>,
    >,
    pub(crate) order: Mutex<VecDeque<ComposedPhysicalKey>>,
}

impl ComposedPhysicalCache {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: RwLock::new(HashMap::new()),
            order: Mutex::new(VecDeque::new()),
        }
    }

    pub(crate) fn get(
        &self,
        key: &ComposedPhysicalKey,
    ) -> Option<PreparedComposeLaunch<composed::RecordedComposeProgram>> {
        self.entries
            .read()
            .expect("composed physical cache lock poisoned")
            .get(key)
            .cloned()
    }

    pub(crate) fn insert(
        &self,
        key: ComposedPhysicalKey,
        launcher: PreparedComposeLaunch<composed::RecordedComposeProgram>,
    ) {
        let mut order = self
            .order
            .lock()
            .expect("composed physical order lock poisoned");
        let mut entries = self
            .entries
            .write()
            .expect("composed physical cache lock poisoned");
        if entries.contains_key(&key) {
            return;
        }
        while entries.len() >= self.capacity {
            match order.pop_front() {
                Some(old_key) => {
                    entries.remove(&old_key);
                }
                None => break,
            }
        }
        entries.insert(key.clone(), launcher);
        order.push_back(key);
    }
}
