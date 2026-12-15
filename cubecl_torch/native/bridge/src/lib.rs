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

mod composed;
mod fused;
mod fusion;

use cubecl::cuda::CudaDevice;
use cubecl::device_handle::{Transport, set_transport};
use cubecl::ir::{ElemType, settings::NarrowBindings};
use cubecl::prelude::*;
use cubecl::server::{Handle, StreamAllocator};
use cubecl::tile::Geometry;
use cubecl::{CompilationObserver, FpCompilation, with_fp_compilation, with_static_sizes};
use cubecl_common::device::Device as _;
use cubecl_environment::stream::StreamId;
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::{
    ComposeBlueprint, ComposeCandidate, ComposePrepared, PreparedComposeLaunch,
};
use cubek_reduce::kernels::{
    PreparedReduceLaunch, ReduceCandidate, ReduceElements, ReducePrepared, ReduceRoutineProblem,
    ReduceTensors, ReduceWorkspace,
};
use cubek_std::Hardware;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// FFI return code when `bridge_launch_prepared` receives a handle ID that has
/// been evicted, released, or never prepared on the target device.
///
/// Returned strictly pre-enqueue (before binding the stream, registering
/// handles, allocating workspace, or submitting any GPU work), so callers may
/// transparently re-prepare and retry exactly once on this code alone.
pub const BRIDGE_ERR_STALE_HANDLE: i32 = 2;

/// Maximum prepared-launch entries retained per device in the bridge handle
/// table before bounded FIFO eviction.
pub const MAX_PREPARED_HANDLES: usize = 1024;

/// Maximum dynamic composed physical launchers retained per device for exact
/// `(ComposeBlueprint, ProgramSpec, fp, ...)` reuse across unseen row counts.
const MAX_COMPOSED_PHYSICAL_CACHE: usize = 256;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Restores the calling thread's CUDA context when dropped, as PyTorch's
/// `CUDAGuard` restores its device: CubeCL makes its device's context current
/// on the thread that runs its server, which with the calling-thread transport
/// is the caller's.
struct ContextGuard(Option<cudarc::driver::sys::CUcontext>);

impl ContextGuard {
    fn new() -> Self {
        Self(cudarc::driver::result::ctx::get_current().ok().flatten())
    }
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        let current = cudarc::driver::result::ctx::get_current().ok().flatten();
        if current != self.0 {
            // SAFETY: the context was current on this thread when the call
            // began, and primary contexts PyTorch uses outlive the process's
            // calls; null (none was current) unbinds.
            let _ = unsafe {
                cudarc::driver::result::ctx::set_current(self.0.unwrap_or(std::ptr::null_mut()))
            };
        }
    }
}

enum BridgeStatus {
    Ok,
    Error(String),
    StaleHandle(String),
}

/// Runs `f`, turning an error, stale handle, or panic into a nonzero return and
/// the thread's last error, with the thread's CUDA context as it found it.
fn guarded_status(f: impl FnOnce() -> BridgeStatus) -> i32 {
    let _context = ContextGuard::new();
    let (code, message) = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(BridgeStatus::Ok) => return 0,
        Ok(BridgeStatus::Error(message)) => (1, message),
        Ok(BridgeStatus::StaleHandle(message)) => (BRIDGE_ERR_STALE_HANDLE, message),
        Err(panic) => (
            1,
            panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic".into()),
        ),
    };
    LAST_ERROR
        .with(|e| *e.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap_or_default());
    code
}

/// Runs `f`, turning an error or a panic into a nonzero return and the
/// thread's last error, with the thread's CUDA context as it found it.
fn guarded(f: impl FnOnce() -> Result<(), String>) -> i32 {
    guarded_status(|| match f() {
        Ok(()) => BridgeStatus::Ok,
        Err(message) => BridgeStatus::Error(message),
    })
}

/// The reason the last failing call on this thread failed. Valid until the
/// thread's next failing call.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Frees a C string allocated and returned by a bridge query function.
///
/// # Safety
///
/// `ptr` must be null or a pointer returned by a bridge function (such as
/// [`bridge_reduce_candidates`]), freed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: `ptr` was allocated with `CString::into_raw`.
        drop(unsafe { CString::from_raw(ptr) });
    }
}

/// Device memory from the caller: `allocate(size, stream, device)` returns a
/// pointer or 0 when out of memory, `free(ptr, stream, device)` returns it.
/// Called on the thread issuing the call that needs the memory.
pub type AllocateFn = extern "C" fn(size: u64, stream: u64, device: u32) -> u64;
pub type FreeFn = extern "C" fn(ptr: u64, stream: u64, device: u32);

#[derive(Clone, Copy)]
struct Callbacks {
    allocate: AllocateFn,
    free: FreeFn,
}

/// The caller's allocator, for one device's streams.
struct CallerAllocator {
    callbacks: Callbacks,
    device: u32,
}

impl StreamAllocator for CallerAllocator {
    fn allocate(&self, size: u64, stream: u64) -> Option<u64> {
        match (self.callbacks.allocate)(size, stream, self.device) {
            0 => None,
            ptr => Some(ptr),
        }
    }

    fn free(&self, ptr: u64, stream: u64) {
        (self.callbacks.free)(ptr, stream, self.device)
    }
}

/// A kernel was compiled: its id (`Debug`), source and PTX.
pub type CompiledFn = extern "C" fn(
    kernel: *const c_char,
    source: *const u8,
    source_len: usize,
    binary: *const u8,
    binary_len: usize,
);

struct CallerObserver(CompiledFn);

impl CompilationObserver for CallerObserver {
    fn compiled(&self, kernel: &KernelId, source: Option<&str>, binary: &[u8]) {
        let kernel = CString::new(format!("{kernel:?}").replace('\0', " ")).unwrap_or_default();
        let source = source.unwrap_or_default();
        (self.0)(
            kernel.as_ptr(),
            source.as_ptr(),
            source.len(),
            binary.as_ptr(),
            binary.len(),
        );
    }
}

/// The most registered handles a device keeps between calls; past it a new
/// address is registered for its call only.
const HANDLE_CACHE: usize = 4096;

/// Prepared plain stored-buffer CubeK reduction entry.
struct PreparedReduceEntry {
    launcher: PreparedReduceLaunch,
    fp: FpCompilation,
    min_input_bytes: u64,
    min_out_bytes: u64,
    requires_workspace: bool,
}

/// Prepared fused prologue+epilogue reduction entry.
struct PreparedFusedEntry {
    prepared: fused::PreparedFusedReduce,
    fp: FpCompilation,
}

/// Prepared composed reduction entry.
struct PreparedComposedEntry {
    prepared: composed::PreparedComposedReduce,
    fp: FpCompilation,
}

/// One device-scoped prepared launch entry stored in [`PreparedTable`].
enum PreparedEntry {
    Reduce(PreparedReduceEntry),
    FusedReduce(Box<PreparedFusedEntry>),
    ComposedReduce(Box<PreparedComposedEntry>),
}

/// Bounded per-device prepared handle table (`MAX_PREPARED_HANDLES`, FIFO
/// eviction, monotonic non-reused `u64` IDs, lock-free warm reads via `RwLock`).
struct PreparedTable {
    capacity: usize,
    entries: RwLock<HashMap<u64, Arc<PreparedEntry>>>,
    /// FIFO insertion order (always locked BEFORE `entries.write()`).
    order: Mutex<VecDeque<u64>>,
    next_id: AtomicU64,
}

impl PreparedTable {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: RwLock::new(HashMap::new()),
            order: Mutex::new(VecDeque::new()),
            next_id: AtomicU64::new(1),
        }
    }

    /// Resolves `handle_id` under a read lock only, cloning `Arc<PreparedEntry>`.
    fn get(&self, handle_id: u64) -> Option<Arc<PreparedEntry>> {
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
    fn insert(&self, entry: PreparedEntry) -> u64 {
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
    fn remove(&self, handle_id: u64) -> bool {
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

    fn len(&self) -> usize {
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
struct ComposedPhysicalKey {
    blueprint: ComposeBlueprint,
    program_spec: Arc<composed::ProgramSpec>,
    active_elems: Vec<(ElemType, bool)>,
    num_scalars: usize,
    has_outer_rows: bool,
    reduced_extent: usize,
    fp: FpCompilation,
    narrow_mask: u64,
}

/// Bounded per-device cache of dynamic (`static_sizes == false`)
/// [`PreparedComposeLaunch`] values keyed by exact [`ComposedPhysicalKey`].
struct ComposedPhysicalCache {
    capacity: usize,
    entries: RwLock<
        HashMap<ComposedPhysicalKey, PreparedComposeLaunch<composed::RecordedComposeProgram>>,
    >,
    order: Mutex<VecDeque<ComposedPhysicalKey>>,
}

impl ComposedPhysicalCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: RwLock::new(HashMap::new()),
            order: Mutex::new(VecDeque::new()),
        }
    }

    fn get(
        &self,
        key: &ComposedPhysicalKey,
    ) -> Option<PreparedComposeLaunch<composed::RecordedComposeProgram>> {
        self.entries
            .read()
            .expect("composed physical cache lock poisoned")
            .get(key)
            .cloned()
    }

    fn insert(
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

/// A device's client, its generic CubeK reduce and composed-reduce candidates,
/// the ids its bound streams were given, the handles registered for external
/// memory, and its bounded prepared-launch state.
struct Bridged {
    index: u32,
    client: Client,
    candidates: Vec<ReduceCandidate>,
    candidate_by_name: HashMap<String, usize>,
    composed_candidates: Vec<ComposeCandidate>,
    composed_candidate_by_name: HashMap<String, usize>,
    streams: RwLock<HashMap<u64, StreamId>>,
    handles: RwLock<HashMap<(u64, u64, u64), Handle>>,
    prepared: PreparedTable,
    composed_physical: ComposedPhysicalCache,
}

static CALLBACKS: OnceLock<Callbacks> = OnceLock::new();
const MAX_DEVICES: usize = 64;
static DEVICES: [OnceLock<Bridged>; MAX_DEVICES] = [const { OnceLock::new() }; MAX_DEVICES];
static DEVICE_INIT: Mutex<()> = Mutex::new(());

fn device(index: u32) -> Result<&'static Bridged, String> {
    let slot = DEVICES
        .get(index as usize)
        .ok_or_else(|| format!("cuda:{index} is past the bridge's {MAX_DEVICES} devices"))?;
    if let Some(bridged) = slot.get() {
        return Ok(bridged);
    }
    let _init = DEVICE_INIT.lock().map_err(|e| e.to_string())?;
    if let Some(bridged) = slot.get() {
        return Ok(bridged);
    }
    let cuda = CudaDevice::new(index as usize);
    set_transport(cuda.to_id(), Transport::CallingThread).map_err(|e| {
        format!("{e}: CubeCL already serves cuda:{index} in this process on another transport")
    })?;
    let client = cubecl::Device::Cuda(cuda).client();
    let hw = Hardware::from_client(&client);
    let candidates = ReduceCandidate::list(&hw);
    let candidate_by_name = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name().to_owned(), i))
        .collect();
    let composed_candidates = ComposeCandidate::list(&hw);
    let composed_candidate_by_name = composed_candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name().to_string(), i))
        .collect();
    let _ = slot.set(Bridged {
        index,
        client,
        candidates,
        candidate_by_name,
        composed_candidates,
        composed_candidate_by_name,
        streams: RwLock::new(HashMap::new()),
        handles: RwLock::new(HashMap::new()),
        prepared: PreparedTable::new(MAX_PREPARED_HANDLES),
        composed_physical: ComposedPhysicalCache::new(MAX_COMPOSED_PHYSICAL_CACHE),
    });
    Ok(slot.get().expect("set above"))
}

impl Bridged {
    /// Looks up a [`ReduceCandidate`] by its opaque CubeK name.
    fn candidate(&self, name: &str) -> Result<&ReduceCandidate, String> {
        let &idx = self
            .candidate_by_name
            .get(name)
            .ok_or_else(|| format!("unknown cubek reduce candidate {name:?}"))?;
        Ok(&self.candidates[idx])
    }

    /// Looks up a [`ComposeCandidate`] by its opaque CubeK name.
    fn composed_candidate(&self, name: &str) -> Result<&ComposeCandidate, String> {
        let &idx = self
            .composed_candidate_by_name
            .get(name)
            .ok_or_else(|| format!("unknown cubek composed reduce candidate {name:?}"))?;
        Ok(&self.composed_candidates[idx])
    }

    /// The id of `stream`, bound on first use with the caller's allocator.
    fn stream(&self, stream: u64) -> Result<StreamId, String> {
        if let Some(id) = self.streams.read().map_err(|e| e.to_string())?.get(&stream) {
            return Ok(*id);
        }
        let mut streams = self.streams.write().map_err(|e| e.to_string())?;
        if let Some(id) = streams.get(&stream) {
            return Ok(*id);
        }
        let callbacks = *CALLBACKS
            .get()
            .ok_or("no allocator installed: call bridge_set_allocator first")?;
        let allocator: Arc<dyn StreamAllocator> = Arc::new(CallerAllocator {
            callbacks,
            device: self.index,
        });
        // SAFETY: the caller hands only streams that live as long as the
        // process (PyTorch's default and pooled streams).
        let id = unsafe { self.client.bind_stream_with(stream, Some(allocator)) }
            .map_err(|e| e.to_string())?;
        streams.insert(stream, id);
        Ok(id)
    }

    /// The handles for `memory` on `id`, registered as needed, and those
    /// registered for this call only (the cache is full), to release after it.
    fn handles(
        &self,
        id: StreamId,
        memory: &[(u64, u64)],
    ) -> Result<(Vec<Handle>, Vec<Handle>), String> {
        // Fast path: single-pass read-only concurrent lookup when every handle is cached.
        {
            let cache = self.handles.read().map_err(|e| e.to_string())?;
            if let Some(handles) = memory
                .iter()
                .map(|&(ptr, bytes)| cache.get(&(id.value, ptr, bytes)).cloned())
                .collect::<Option<Vec<_>>>()
            {
                return Ok((handles, Vec::new()));
            }
        }
        let mut cache = self.handles.write().map_err(|e| e.to_string())?;
        let (mut handles, mut temporary) = (Vec::with_capacity(memory.len()), Vec::new());
        for &(ptr, bytes) in memory {
            if let Some(handle) = cache.get(&(id.value, ptr, bytes)) {
                handles.push(handle.clone());
                continue;
            }
            // SAFETY: the caller keeps the memory alive until the stream has
            // run the work issued with it.
            let handle = match unsafe { self.client.register_external(ptr, bytes) } {
                Ok(handle) => handle,
                Err(error) => {
                    for handle in temporary {
                        let _ = self.client.unregister_external(handle);
                    }
                    return Err(error.to_string());
                }
            };
            if cache.len() < HANDLE_CACHE {
                cache.insert((id.value, ptr, bytes), handle.clone());
            } else {
                temporary.push(handle.clone());
            }
            handles.push(handle);
        }
        Ok((handles, temporary))
    }

    /// Releases the handles of `memory` on `id`, after a failed call, so no
    /// failure claim outlives it. Another thread's call on the same stream
    /// with the same memory, at the same moment, then fails too.
    fn forget(&self, id: StreamId, memory: &[(u64, u64)]) {
        if let Ok(mut cache) = self.handles.write() {
            for &(ptr, bytes) in memory {
                if let Some(handle) = cache.remove(&(id.value, ptr, bytes)) {
                    let _ = self.client.unregister_external(handle);
                }
            }
        }
    }

    /// Runs `f` on `stream` with `fp`, borrowing each `(ptr, bytes)` in
    /// `memory` as a handle for the call.
    fn call(
        &self,
        stream: u64,
        fp: FpCompilation,
        memory: &[(u64, u64)],
        f: impl FnOnce(&Client, &[Handle]) -> Result<(), String>,
    ) -> Result<(), String> {
        let id = self.stream(stream)?;
        id.executes(|| {
            let client = &self.client;
            let (handles, temporary) = self.handles(id, memory)?;
            let result = with_fp_compilation(fp, || f(client, &handles))
                // A launch that failed to enqueue claims what it was given
                // instead of returning an error: ask, so it is raised here.
                .and_then(|()| client.check(&handles).map_err(|e| e.to_string()));
            for handle in temporary {
                let _ = client.unregister_external(handle);
            }
            if result.is_err() {
                self.forget(id, memory);
            }
            result
        })
    }
}

/// Installs the allocator every bound stream's own device memory comes from.
/// Once per process, before the first launch.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_set_allocator(allocate: AllocateFn, free: FreeFn) -> i32 {
    guarded(|| {
        CALLBACKS
            .set(Callbacks { allocate, free })
            .map_err(|_| "an allocator is already installed".to_string())
    })
}

/// Creates the client for `cuda:device` on the calling-thread transport.
/// Compiles nothing; later calls create it on first use too.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_init(device_index: u32) -> i32 {
    guarded(|| device(device_index).map(|_| ()))
}

/// Reports every kernel compiled for `cuda:device` from now on to `compiled`.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_set_observer(device_index: u32, compiled: CompiledFn) -> i32 {
    guarded(|| {
        device(device_index)?
            .client
            .set_compilation_observer(Some(Arc::new(CallerObserver(compiled))))
            .map_err(|e| e.to_string())
    })
}

/// The floating-point settings a launch is compiled with: each of
/// `contraction` and `precise_division` is 0 (off), 1 (on) or -1 (NVRTC's
/// default).
fn fp(contraction: i32, precise_division: i32) -> FpCompilation {
    let setting = |value: i32| match value {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    FpCompilation {
        contraction: setting(contraction),
        precise_division: setting(precise_division),
    }
}

unsafe fn read_cstr(ptr: *const c_char, label: &str) -> Result<&str, String> {
    if ptr.is_null() {
        return Err(format!("{label} pointer is null"));
    }
    // SAFETY: caller guarantees `ptr` is a NUL-terminated UTF-8 C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("{label}: {e}"))
}

fn parse_elem(ptr: *const c_char, label: &str) -> Result<ElemType, String> {
    // SAFETY: forwarded from C ABI caller.
    let name = unsafe { read_cstr(ptr, label)? };
    cubecl_stage0::replay::elem(name).map_err(|e| format!("{label} {name:?}: {e}"))
}

fn cube_count_json(count: &CubeCount) -> Value {
    match count {
        CubeCount::Static(x, y, z) => json!([x, y, z]),
        CubeCount::Dynamic(_) => json!(null),
    }
}

#[cube(launch_unchecked)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// `output[i] = input[i] + 1` for `n` float32 values, on `stream`: the
/// bridge's own test kernel, for ordering and lifetime checks.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_test_add_one(
    device_index: u32,
    stream: u64,
    input: u64,
    output: u64,
    n: u64,
) -> i32 {
    guarded(|| {
        let bytes = n * 4;
        device(device_index)?.call(
            stream,
            FpCompilation::default(),
            &[(input, bytes), (output, bytes)],
            |client, handles| {
                // SAFETY: both handles cover `n` values, and the kernel
                // bounds its index by the output's length.
                unsafe {
                    add_one::launch_unchecked(
                        client,
                        CubeCount::new_1d(n.div_ceil(256).max(1) as u32),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(handles[0].clone(), n as usize),
                        BufferArg::from_raw_parts(handles[1].clone(), n as usize),
                    )
                };
                Ok(())
            },
        )
    })
}

fn query_reduce_candidates(
    bridged: &Bridged,
    input_geom: &Geometry,
    out_geom: &Geometry,
    axis: usize,
    elements: ReduceElements,
    has_epilogue: bool,
) -> Result<Value, String> {
    let problem =
        ReduceRoutineProblem::stated(input_geom, out_geom, axis, ReduceOperation::Sum, elements)
            .with_unbounded_scratch();
    let ws_bytes = ReduceWorkspace::bytes_for(
        &bridged.client,
        input_geom.shape(),
        axis,
        ReduceOperation::Sum,
        elements,
        cubek_reduce::ReduceOutputMode::Single,
    );

    let mut prepared_groups: Vec<ReducePrepared> = Vec::new();
    let mut entries: Vec<Value> = Vec::with_capacity(bridged.candidates.len());
    for candidate in &bridged.candidates {
        let is_atomic = candidate.is_atomic();
        let requires_workspace = candidate.requires_workspace();
        if has_epilogue && is_atomic {
            entries.push(json!({
                "name": candidate.name(),
                "applicable": false,
                "decline_reason": "atomic hypercube adds partials across cubes and cannot fuse an output destination",
                "is_atomic": is_atomic,
                "requires_workspace": requires_workspace,
            }));
            continue;
        }
        match candidate.try_prepare_problem(&problem) {
            Ok(prepared) => {
                let group = match prepared_groups.iter().position(|p| p == &prepared) {
                    Some(idx) => idx,
                    None => {
                        let idx = prepared_groups.len();
                        prepared_groups.push(prepared.clone());
                        idx
                    }
                };
                let launch = prepared.launch();
                let estimate = candidate.estimate_problem(&problem).map(|est| {
                    json!({
                        "cubes": est.cubes,
                        "units": est.cube.units,
                        "shared_memory": est.cube.shared_memory,
                        "demand_bytes": est.demand.as_ref().map(|w| w.bytes),
                        "demand_ops": est.demand.as_ref().map(|w| w.compute_ops),
                        "stages": est.staging.as_ref().map(|s| s.stages),
                    })
                });
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": true,
                    "decline_reason": null,
                    "is_atomic": is_atomic,
                    "requires_workspace": requires_workspace,
                    "prepared_group": group,
                    "cube_count": cube_count_json(&launch.cube_count),
                    "cube_dim": [launch.cube_dim.x, launch.cube_dim.y, launch.cube_dim.z],
                    "estimate": estimate,
                }));
            }
            Err(decline) => {
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": false,
                    "decline_reason": format!("{decline}"),
                    "is_atomic": is_atomic,
                    "requires_workspace": requires_workspace,
                }));
            }
        }
    }
    let hw = Hardware::from_client(&bridged.client);
    let cubek_selected = ReduceCandidate::select_by_rule(&hw, &problem);
    Ok(json!({
        "cubek_selected": cubek_selected,
        "workspace_bytes": {
            "partials": ws_bytes.partials_bytes,
            "partial_indices": ws_bytes.partial_indices_bytes,
            "arrivals": ws_bytes.arrivals_bytes,
        },
        "candidates": entries,
    }))
}

/// Queries CubeK's generic [`ReduceCandidate`] list for a sum reduction problem
/// on `device_index`, returning a newly allocated JSON string in `*out_json`
/// (free with [`bridge_free_string`]).
///
/// The JSON payload reports:
/// - `workspace_bytes`: `{partials, partial_indices, arrivals}` from
///   [`ReduceWorkspace::bytes_for`],
/// - `candidates`: every candidate from `ReduceCandidate::list(hw)` with its
///   opaque `name`, `applicable`, `decline_reason`, `is_atomic`,
///   `requires_workspace`, `prepared_group` (matching equal `ReducePrepared`
///   compilations), `cube_count`, `cube_dim`, and `estimate`.
///
/// # Safety
///
/// `shape`, `strides`, `out_shape`, and `out_strides` must point to `rank`
/// `u64` values each; dtype pointers must be NUL-terminated C strings;
/// `out_json` must be a valid non-null pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_reduce_candidates(
    device_index: u32,
    shape: *const u64,
    strides: *const u64,
    out_shape: *const u64,
    out_strides: *const u64,
    rank: u32,
    axis: u32,
    input_dtype: *const c_char,
    acc_dtype: *const c_char,
    output_dtype: *const c_char,
    has_epilogue: i32,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let rank = rank as usize;
        if rank == 0 {
            return Err("rank must be at least 1".into());
        }
        if shape.is_null() || strides.is_null() || out_shape.is_null() || out_strides.is_null() {
            return Err("shape or strides pointer is null".into());
        }
        let axis = axis as usize;
        if axis >= rank {
            return Err(format!("axis {axis} out of range for rank {rank}"));
        }
        // SAFETY: caller passes `rank` u64 entries in each slice.
        let in_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *shape.add(i) as usize })
            .collect();
        let in_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *strides.add(i) as usize })
            .collect();
        let o_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_shape.add(i) as usize })
            .collect();
        let o_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_strides.add(i) as usize })
            .collect();
        let elements = ReduceElements {
            input: parse_elem(input_dtype, "input_dtype")?,
            accumulator: parse_elem(acc_dtype, "acc_dtype")?,
            out: parse_elem(output_dtype, "output_dtype")?,
        };
        let in_axes: Vec<(usize, usize)> = in_shape
            .iter()
            .copied()
            .zip(in_strides.iter().copied())
            .collect();
        let out_axes: Vec<(usize, usize)> = o_shape
            .iter()
            .copied()
            .zip(o_strides.iter().copied())
            .collect();
        let input_geom = Geometry::new(&in_axes);
        let out_geom = Geometry::new(&out_axes);
        let bridged = device(device_index)?;
        let payload = query_reduce_candidates(
            bridged,
            &input_geom,
            &out_geom,
            axis,
            elements,
            has_epilogue != 0,
        )?;
        let cstr = CString::new(payload.to_string()).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Queries CubeK's generic [`ReduceCandidate`] list for a fused reduction
/// (`descriptor` + `layout` JSON) on `device_index`, returning a newly
/// allocated JSON string in `*out_json` (free with [`bridge_free_string`]).
///
/// # Safety
///
/// `descriptor` and `layout` must be NUL-terminated C strings; `out_json` must
/// be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_fused_reduce_candidates(
    device_index: u32,
    descriptor: *const c_char,
    layout: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let parse_json = |p: *const c_char, label: &str| -> Result<Value, String> {
            let s = unsafe { read_cstr(p, label)? };
            serde_json::from_str(s).map_err(|e| format!("{label}: {e}"))
        };
        let descriptor = parse_json(descriptor, "descriptor")?;
        let layout = parse_json(layout, "layout")?;
        let body = fused::FusedBody::new(&descriptor, &layout).map_err(|e| e.to_string())?;
        let elements = fused::elements(&descriptor, &body).map_err(|e| e.to_string())?;
        let bridged = device(device_index)?;
        let payload = query_reduce_candidates(
            bridged,
            &body.input_geometry(),
            &body.output_geometry(),
            body.axis(),
            elements,
            true,
        )?;
        let cstr = CString::new(payload.to_string()).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Launches a plain stored-input / stored-output CubeK sum reduction by opaque
/// `candidate_name` over arbitrary `(shape, strides)` -> `(out_shape, out_strides)`
/// along `axis`.
///
/// When `candidate.requires_workspace()` is true, `ws_*` provide the caller's
/// stream-ordered `ReduceWorkspace` buffers (`partials`, `partial_indices`,
/// `arrivals`); otherwise pass zeros.
///
/// # Safety
///
/// `shape`, `strides`, `out_shape`, `out_strides` must hold `rank` `u64`
/// values; `input_dtype`, `acc_dtype`, `output_dtype`, `candidate_name` must
/// be NUL-terminated C strings.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_reduce_launch(
    device_index: u32,
    stream: u64,
    input_ptr: u64,
    input_bytes: u64,
    out_ptr: u64,
    out_bytes: u64,
    shape: *const u64,
    strides: *const u64,
    out_shape: *const u64,
    out_strides: *const u64,
    rank: u32,
    axis: u32,
    input_dtype: *const c_char,
    acc_dtype: *const c_char,
    output_dtype: *const c_char,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let rank = rank as usize;
        if rank == 0 {
            return Err("rank must be at least 1".into());
        }
        if shape.is_null() || strides.is_null() || out_shape.is_null() || out_strides.is_null() {
            return Err("shape or strides pointer is null".into());
        }
        let axis = axis as usize;
        if axis >= rank {
            return Err(format!("axis {axis} out of range for rank {rank}"));
        }
        let in_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *shape.add(i) as usize })
            .collect();
        let in_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *strides.add(i) as usize })
            .collect();
        let o_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_shape.add(i) as usize })
            .collect();
        let o_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_strides.add(i) as usize })
            .collect();
        let elements = ReduceElements {
            input: parse_elem(input_dtype, "input_dtype")?,
            accumulator: parse_elem(acc_dtype, "acc_dtype")?,
            out: parse_elem(output_dtype, "output_dtype")?,
        };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let bridged = device(device_index)?;
        let candidate = bridged.candidate(cname)?;
        let has_ws =
            candidate.requires_workspace() || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!("candidate {cname:?} requires a complete workspace"));
        }
        let mut memory = vec![(input_ptr, input_bytes), (out_ptr, out_bytes)];
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        bridged.call(
            stream,
            fp(contraction, precise_division),
            &memory,
            |client, handles| {
                // SAFETY: caller guarantees shapes/strides stay within the
                // registered external buffer bounds.
                let (input, output) = unsafe {
                    (
                        TensorBinding::from_raw_parts(
                            handles[0].clone(),
                            in_strides.clone().into(),
                            in_shape.clone().into(),
                        ),
                        TensorBinding::from_raw_parts(
                            handles[1].clone(),
                            o_strides.clone().into(),
                            o_shape.clone().into(),
                        ),
                    )
                };
                let mut tensors =
                    ReduceTensors::new(client, input, output, axis, ReduceOperation::Sum, elements)
                        .map_err(|e| format!("{e}"))?;
                if has_ws {
                    tensors = tensors.with_workspace(ReduceWorkspace {
                        partials: handles[2].clone(),
                        partial_indices: handles[3].clone(),
                        arrivals: handles[4].clone(),
                    });
                }
                let run = || candidate.launch(&tensors);
                match static_sizes {
                    0 => run(),
                    _ => with_static_sizes(run),
                }
                .map_err(|e| format!("{e}"))
            },
        )
    })
}

struct ParsedFused {
    body: fused::FusedBody,
    elements: ReduceElements,
    elems: Vec<ElemType>,
}

type FusedCache = RwLock<HashMap<String, HashMap<String, Arc<ParsedFused>>>>;

static FUSED_CACHE: OnceLock<FusedCache> = OnceLock::new();

fn parsed_fused(desc_str: &str, layout_str: &str) -> Result<Arc<ParsedFused>, String> {
    let cache = FUSED_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("fused cache lock poisoned")
        .get(desc_str)
        .and_then(|by_layout| by_layout.get(layout_str))
        .cloned()
    {
        return Ok(hit);
    }
    let descriptor: Value =
        serde_json::from_str(desc_str).map_err(|e| format!("descriptor: {e}"))?;
    let layout: Value = serde_json::from_str(layout_str).map_err(|e| format!("layout: {e}"))?;
    let body = fused::FusedBody::new(&descriptor, &layout).map_err(|e| e.to_string())?;
    let elements = fused::elements(&descriptor, &body).map_err(|e| e.to_string())?;
    let declared = descriptor["buffers"].as_array().ok_or("buffers missing")?;
    let elems = declared
        .iter()
        .map(|b| {
            cubecl_stage0::replay::elem(b["dtype"].as_str().unwrap_or_default())
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let entry = Arc::new(ParsedFused {
        body,
        elements,
        elems,
    });
    let mut map = cache.write().expect("fused cache lock poisoned");
    if map.values().map(HashMap::len).sum::<usize>() >= 1024 {
        map.clear();
    }
    map.entry(desc_str.to_owned())
        .or_default()
        .insert(layout_str.to_owned(), entry.clone());
    Ok(entry)
}

/// Launches a fused prologue+epilogue reduction over `cubek-reduce`'s
/// `TileOperand` + `DestinationLaunch` seam using opaque `candidate_name`.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_fused_reduce(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    layout: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_fused(desc_str, layout_str)?;
        if parsed.elems.len() != count as usize {
            return Err(format!(
                "{count} buffers for {} declared",
                parsed.elems.len()
            ));
        }
        let bridged = device(device_index)?;
        let candidate = bridged.candidate(cname)?;
        let has_ws =
            candidate.requires_workspace() || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!("candidate {cname:?} requires a complete workspace"));
        }
        let count = count as usize;
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        // SAFETY: caller passes `count` pointers and sizes.
        let mut memory: Vec<(u64, u64)> = (0..count)
            .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
            .collect();
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        bridged.call(
            stream,
            fp(contraction, precise_division),
            &memory,
            |client, handles| {
                let buffers: Vec<(Handle, ElemType, usize)> = handles[..count]
                    .iter()
                    .zip(&parsed.elems)
                    .zip(&memory[..count])
                    .map(|((handle, elem), (_, size))| {
                        let len = *size as usize / elem.size();
                        (handle.clone(), *elem, len)
                    })
                    .collect();
                let workspace = has_ws.then(|| ReduceWorkspace {
                    partials: handles[count].clone(),
                    partial_indices: handles[count + 1].clone(),
                    arrivals: handles[count + 2].clone(),
                });
                fused::launch(
                    client,
                    candidate,
                    parsed.body.clone(),
                    parsed.elements,
                    &buffers,
                    workspace,
                )
            },
        )
    })
}

struct ParsedComposed {
    body: composed::ComposedBody,
    elems: Vec<ElemType>,
}

type ComposedSemanticCache = RwLock<HashMap<(String, bool), Arc<composed::ComposedSemantic>>>;
type ComposedCache = RwLock<HashMap<String, HashMap<String, Arc<ParsedComposed>>>>;

static COMPOSED_SEMANTIC_CACHE: OnceLock<ComposedSemanticCache> = OnceLock::new();
static COMPOSED_CACHE: OnceLock<ComposedCache> = OnceLock::new();

fn parsed_composed_semantic(
    desc_str: &str,
    has_outer_rows: bool,
) -> Result<Arc<composed::ComposedSemantic>, String> {
    let cache = COMPOSED_SEMANTIC_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("composed semantic cache lock poisoned")
        .get(&(desc_str.to_owned(), has_outer_rows))
        .cloned()
    {
        return Ok(hit);
    }
    let descriptor: Value =
        serde_json::from_str(desc_str).map_err(|e| format!("descriptor: {e}"))?;
    let semantic = Arc::new(
        composed::ComposedSemantic::new(&descriptor, has_outer_rows).map_err(|e| e.to_string())?,
    );
    let mut map = cache
        .write()
        .expect("composed semantic cache lock poisoned");
    if map.len() >= 1024 {
        map.clear();
    }
    map.insert((desc_str.to_owned(), has_outer_rows), semantic.clone());
    Ok(semantic)
}

fn parsed_composed(desc_str: &str, layout_str: &str) -> Result<Arc<ParsedComposed>, String> {
    let cache = COMPOSED_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("composed cache lock poisoned")
        .get(desc_str)
        .and_then(|by_layout| by_layout.get(layout_str))
        .cloned()
    {
        return Ok(hit);
    }
    let layout: Value = serde_json::from_str(layout_str).map_err(|e| format!("layout: {e}"))?;
    let parts = composed::parse_layout_parts(&layout).map_err(|e| e.to_string())?;
    let semantic = parsed_composed_semantic(desc_str, parts.has_outer_rows)?;
    let elems = semantic.declared_elems.clone();
    let body = composed::ComposedBody::from_semantic_parts(
        semantic,
        parts.outer,
        parts.outer_strides,
        parts.extent,
        parts.step,
    )
    .map_err(|e| e.to_string())?;
    let entry = Arc::new(ParsedComposed { body, elems });
    let mut map = cache.write().expect("composed cache lock poisoned");
    if map.values().map(HashMap::len).sum::<usize>() >= 1024 {
        map.clear();
    }
    map.entry(desc_str.to_owned())
        .or_default()
        .insert(layout_str.to_owned(), entry.clone());
    Ok(entry)
}

fn query_composed_candidates(
    bridged: &Bridged,
    body: &composed::ComposedBody,
) -> Result<Value, String> {
    let problem = body.problem();
    let mut prepared_groups: Vec<ComposePrepared> = Vec::new();
    let mut entries: Vec<Value> = Vec::with_capacity(bridged.composed_candidates.len());
    for candidate in &bridged.composed_candidates {
        let is_held = candidate.is_held();
        match candidate.try_prepare_problem(&problem) {
            Ok(prepared) => {
                let group = match prepared_groups.iter().position(|p| p == &prepared) {
                    Some(idx) => idx,
                    None => {
                        let idx = prepared_groups.len();
                        prepared_groups.push(prepared.clone());
                        idx
                    }
                };
                let launch = prepared.launch();
                let estimate = candidate.estimate_problem(&problem).map(|est| {
                    json!({
                        "cubes": est.cubes,
                        "units": est.cube.units,
                        "shared_memory": est.cube.shared_memory,
                        "demand_bytes": est.demand.as_ref().map(|w| w.bytes),
                        "demand_ops": est.demand.as_ref().map(|w| w.compute_ops),
                        "stages": est.staging.as_ref().map(|s| s.stages),
                        "registers": est.work.as_ref().map(|w| w.registers),
                    })
                });
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": true,
                    "decline_reason": null,
                    "is_held": is_held,
                    "prepared_group": group,
                    "lane_count": prepared.lane_count(),
                    "cube_count": cube_count_json(&launch.cube_count),
                    "cube_dim": [launch.cube_dim.x, launch.cube_dim.y, launch.cube_dim.z],
                    "shared_memory": prepared.shared_memory(),
                    "estimate": estimate,
                }));
            }
            Err(decline) => {
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": false,
                    "decline_reason": format!("{decline}"),
                    "is_held": is_held,
                }));
            }
        }
    }
    let hw = Hardware::from_client(&bridged.client);
    let cubek_selected = ComposeCandidate::select_by_rule(&hw, &problem);
    Ok(json!({
        "cubek_selected": cubek_selected,
        "barrier_count": body.compose_spec.barrier_count(),
        "max_items_per_barrier": body.compose_spec.max_items_per_barrier(),
        "has_final_element_stage": body.compose_spec.has_final_element_stage,
        "held_slots": body.retention.physical_held_slots.len(),
        "live_bytes_per_elem": body.retention.live_bytes_per_elem,
        "outer_live_words": body.retention.outer_live_words,
        "streaming_recompute_ops_per_elem": body.retention.streaming_recompute_ops_per_elem,
        "storage_elem": format!("{:?}", body.storage_elem),
        "candidates": entries,
    }))
}

/// Queries CubeK's generic [`ComposeCandidate`] list for a composed reduction
/// (`descriptor` + `layout` JSON, plus optional runtime `scalars`) on
/// `device_index`, returning a newly allocated JSON string in `*out_json`
/// (free with [`bridge_free_string`]).
///
/// # Safety
///
/// `descriptor` and `layout` must be NUL-terminated C strings; `scalars` must
/// point to `scalar_count` `i64` values when `scalar_count > 0`; `out_json`
/// must be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_composed_reduce_candidates(
    device_index: u32,
    descriptor: *const c_char,
    layout: *const c_char,
    scalars: *const i64,
    scalar_count: u32,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        // SAFETY: caller passes `scalar_count` i64 values when non-zero.
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        let bridged = device(device_index)?;
        let payload = query_composed_candidates(bridged, &parsed.body)?;
        let cstr = CString::new(payload.to_string()).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Launches a composed reduction (`descriptor` + `layout` JSON + runtime
/// `scalars`) over CubeK's `ComposeCandidate` seam using either an opaque
/// `candidate_name` or the sentinel `"CUBEK_RULE"` / `"cubek_rule"` (which
/// resolves `ComposeCandidate::select_by_rule` dynamically for the current
/// runtime problem).
///
/// Preserves the runtime-bridge contract: `ContextGuard`, `CallerAllocator`,
/// `with_fp_compilation`, `with_static_sizes`, external handle caching, and
/// compilation observation.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each;
/// `scalars` must point to `scalar_count` `i64` values when `scalar_count > 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_composed_reduce_launch(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    layout: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    candidate_name: *const c_char,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        let count = count as usize;
        if parsed.elems.len() != count {
            return Err(format!(
                "{count} buffers for {} declared",
                parsed.elems.len()
            ));
        }
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        // SAFETY: caller passes `scalar_count` i64 values when non-zero.
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        // SAFETY: caller passes `count` pointers and sizes.
        let memory: Vec<(u64, u64)> = (0..count)
            .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
            .collect();
        for (i, ((_, size), elem)) in memory.iter().zip(&parsed.elems).enumerate() {
            let elem_bytes = elem.size() as u64;
            if *size % elem_bytes != 0 {
                return Err(format!(
                    "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                ));
            }
        }
        let bridged = device(device_index)?;
        let candidate = if matches!(cname, "CUBEK_RULE" | "cubek_rule") {
            let hw = Hardware::from_client(&bridged.client);
            let problem = parsed.body.problem();
            let selected = ComposeCandidate::select_by_rule(&hw, &problem).ok_or_else(|| {
                "CUBEK_RULE found no applicable composed reduce candidate".to_string()
            })?;
            bridged.composed_candidate(&selected)?
        } else {
            bridged.composed_candidate(cname)?
        };
        bridged.call(
            stream,
            fp(contraction, precise_division),
            &memory,
            |client, handles| {
                let buffers: Vec<(Handle, ElemType, usize)> = handles
                    .iter()
                    .zip(&parsed.elems)
                    .zip(&memory)
                    .map(|((handle, elem), (_, size))| {
                        let len = *size as usize / elem.size();
                        (handle.clone(), *elem, len)
                    })
                    .collect();
                let buf_aligns: Vec<usize> = memory
                    .iter()
                    .map(|&(ptr, _)| {
                        if ptr == 0 {
                            16
                        } else {
                            ptr.isolate_lowest_one().min(16) as usize
                        }
                    })
                    .collect();
                let run = || {
                    composed::launch_with_aligns(
                        client,
                        candidate,
                        &parsed.body,
                        &buffers,
                        &buf_aligns,
                        &runtime_scalars,
                    )
                };
                match static_sizes {
                    0 => run(),
                    _ => with_static_sizes(run),
                }
            },
        )
    })
}

/// Fast CubeK-owned candidate selection query for dynamic `CUBEK_RULE`
/// composed reductions: runs `ComposeCandidate::select_by_rule` +
/// `try_prepare_problem` on `body.problem()` without enumerating or serializing
/// all ~30 candidates to JSON.
///
/// Writes a newly allocated C string naming the selected applicable candidate
/// into `*out_name` (free with [`bridge_free_string`]).
///
/// # Safety
///
/// `descriptor` and `layout` must be NUL-terminated C strings; `scalars` must
/// point to `scalar_count` `i64` values when `scalar_count > 0`; `out_name`
/// must be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_composed_reduce_select(
    device_index: u32,
    descriptor: *const c_char,
    layout: *const c_char,
    scalars: *const i64,
    scalar_count: u32,
    out_name: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_name.is_null() {
            return Err("out_name pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        // SAFETY: caller passes `scalar_count` i64 values when non-zero.
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let problem = parsed.body.problem();
        let selected = ComposeCandidate::select_by_rule(&hw, &problem).ok_or_else(|| {
            "CUBEK_RULE found no applicable composed reduce candidate".to_string()
        })?;
        let candidate = bridged.composed_candidate(&selected)?;
        candidate
            .try_prepare_problem(&problem)
            .map_err(|decline| format!("selected candidate {selected:?} declined: {decline}"))?;
        let cstr = CString::new(selected).map_err(|e| e.to_string())?;
        // SAFETY: `out_name` is checked non-null above.
        unsafe { *out_name = cstr.into_raw() };
        Ok(())
    })
}

fn ptr_align(ptr: u64) -> usize {
    if ptr == 0 {
        16
    } else {
        ptr.isolate_lowest_one().min(16) as usize
    }
}

/// Prepares a stored-buffer CubeK sum reduction once on `device_index` and
/// returns its bounded table handle ID in `*out_handle` (monotonic, never 0).
///
/// # Safety
///
/// `shape`, `strides`, `out_shape`, `out_strides` must hold `rank` `u64`
/// values; `input_dtype`, `acc_dtype`, `output_dtype`, `candidate_name` must
/// be NUL-terminated C strings; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_reduce(
    device_index: u32,
    stream: u64,
    input_ptr: u64,
    input_bytes: u64,
    out_ptr: u64,
    out_bytes: u64,
    shape: *const u64,
    strides: *const u64,
    out_shape: *const u64,
    out_strides: *const u64,
    rank: u32,
    axis: u32,
    input_dtype: *const c_char,
    acc_dtype: *const c_char,
    output_dtype: *const c_char,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let rank = rank as usize;
        if rank == 0 {
            return Err("rank must be at least 1".into());
        }
        if shape.is_null() || strides.is_null() || out_shape.is_null() || out_strides.is_null() {
            return Err("shape or strides pointer is null".into());
        }
        let axis = axis as usize;
        if axis >= rank {
            return Err(format!("axis {axis} out of range for rank {rank}"));
        }
        let in_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *shape.add(i) as usize })
            .collect();
        let in_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *strides.add(i) as usize })
            .collect();
        let o_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_shape.add(i) as usize })
            .collect();
        let o_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_strides.add(i) as usize })
            .collect();
        let elements = ReduceElements {
            input: parse_elem(input_dtype, "input_dtype")?,
            accumulator: parse_elem(acc_dtype, "acc_dtype")?,
            out: parse_elem(output_dtype, "output_dtype")?,
        };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let bridged = device(device_index)?;
        let candidate = bridged.candidate(cname)?;
        let has_ws =
            candidate.requires_workspace() || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!("candidate {cname:?} requires a complete workspace"));
        }
        let mut memory = vec![(input_ptr, input_bytes), (out_ptr, out_bytes)];
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        let fp_cfg = fp(contraction, precise_division);
        let mut prepared_out: Option<PreparedReduceLaunch> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            // SAFETY: caller guarantees shapes/strides stay within registered bounds.
            let (input, output) = unsafe {
                (
                    TensorBinding::from_raw_parts(
                        handles[0].clone(),
                        in_strides.clone().into(),
                        in_shape.clone().into(),
                    ),
                    TensorBinding::from_raw_parts(
                        handles[1].clone(),
                        o_strides.clone().into(),
                        o_shape.clone().into(),
                    ),
                )
            };
            let mut tensors =
                ReduceTensors::new(client, input, output, axis, ReduceOperation::Sum, elements)
                    .map_err(|e| format!("{e}"))?;
            if has_ws {
                tensors = tensors.with_workspace(ReduceWorkspace {
                    partials: handles[2].clone(),
                    partial_indices: handles[3].clone(),
                    arrivals: handles[4].clone(),
                });
            }
            let run = || candidate.prepare_launch(&tensors);
            let launcher = match static_sizes {
                0 => run(),
                _ => with_static_sizes(run),
            }
            .map_err(|e| format!("{e}"))?;
            prepared_out = Some(launcher);
            Ok(())
        })?;
        let launcher =
            prepared_out.ok_or_else(|| "reduce prepare produced no launcher".to_string())?;
        let requires_workspace = launcher.requires_workspace();
        let handle_id = bridged
            .prepared
            .insert(PreparedEntry::Reduce(PreparedReduceEntry {
                launcher,
                fp: fp_cfg,
                min_input_bytes: input_bytes,
                min_out_bytes: out_bytes,
                requires_workspace,
            }));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Prepares a fused prologue+epilogue CubeK reduction once on `device_index`
/// and returns its bounded table handle ID in `*out_handle`.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each;
/// `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_fused_reduce(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    layout: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_fused(desc_str, layout_str)?;
        let count = count as usize;
        if parsed.elems.len() != count {
            return Err(format!(
                "{count} buffers for {} declared",
                parsed.elems.len()
            ));
        }
        let bridged = device(device_index)?;
        let candidate = bridged.candidate(cname)?;
        let has_ws =
            candidate.requires_workspace() || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!("candidate {cname:?} requires a complete workspace"));
        }
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        let mut memory: Vec<(u64, u64)> = (0..count)
            .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
            .collect();
        for (i, ((_, size), elem)) in memory.iter().zip(&parsed.elems).enumerate() {
            let elem_bytes = elem.size() as u64;
            if *size % elem_bytes != 0 {
                return Err(format!(
                    "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                ));
            }
        }
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        let fp_cfg = fp(contraction, precise_division);
        let mut prepared_out: Option<fused::PreparedFusedReduce> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            let buffers: Vec<(Handle, ElemType, usize)> = handles[..count]
                .iter()
                .zip(&parsed.elems)
                .zip(&memory[..count])
                .map(|((handle, elem), (_, size))| {
                    let len = *size as usize / elem.size();
                    (handle.clone(), *elem, len)
                })
                .collect();
            let workspace = has_ws.then(|| ReduceWorkspace {
                partials: handles[count].clone(),
                partial_indices: handles[count + 1].clone(),
                arrivals: handles[count + 2].clone(),
            });
            let prep = fused::prepare(
                client,
                candidate,
                &parsed.body,
                parsed.elements,
                parsed.elems.clone(),
                &buffers,
                workspace,
            )?;
            prepared_out = Some(prep);
            Ok(())
        })?;
        let prepared =
            prepared_out.ok_or_else(|| "fused prepare produced no launcher".to_string())?;
        let handle_id =
            bridged
                .prepared
                .insert(PreparedEntry::FusedReduce(Box::new(PreparedFusedEntry {
                    prepared,
                    fp: fp_cfg,
                })));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Prepares a composed schema-3 CubeK reduction once on `device_index` and
/// returns its bounded table handle ID in `*out_handle`.
///
/// Preserves CubeK's ownership of candidate selection (`select_by_rule` +
/// `try_prepare_problem`). For dynamic (`static_sizes == 0`) shapes, reuses a
/// previously compiled [`PreparedComposeLaunch`] only when the exact
/// `(ComposeBlueprint, ProgramSpec, active_elems, num_scalars, has_outer_rows,
/// reduced_extent, fp, narrow_mask)` matches.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each;
/// `scalars` must point to `scalar_count` `i64` values when `scalar_count > 0`;
/// `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_composed_reduce(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    layout: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    candidate_name: *const c_char,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        let count = count as usize;
        if parsed.elems.len() != count {
            return Err(format!(
                "{count} buffers for {} declared",
                parsed.elems.len()
            ));
        }
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        let memory: Vec<(u64, u64)> = (0..count)
            .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
            .collect();
        for (i, ((_, size), elem)) in memory.iter().zip(&parsed.elems).enumerate() {
            let elem_bytes = elem.size() as u64;
            if *size % elem_bytes != 0 {
                return Err(format!(
                    "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                ));
            }
        }
        let buf_aligns: Vec<usize> = memory.iter().map(|&(ptr, _)| ptr_align(ptr)).collect();
        let bridged = device(device_index)?;
        let problem = parsed.body.problem();
        let candidate = if matches!(cname, "CUBEK_RULE" | "cubek_rule") {
            let hw = Hardware::from_client(&bridged.client);
            let selected = ComposeCandidate::select_by_rule(&hw, &problem).ok_or_else(|| {
                "CUBEK_RULE found no applicable composed reduce candidate".to_string()
            })?;
            bridged.composed_candidate(&selected)?
        } else {
            bridged.composed_candidate(cname)?
        };
        let fp_cfg = fp(contraction, precise_division);
        let is_static = static_sizes != 0;

        // Ask CubeK for the exact physical preparation first (`ComposeBlueprint`).
        let cube_prep = candidate
            .try_prepare_problem(&problem)
            .map_err(|e| format!("{e}"))?;
        let is_held = cube_prep.is_held();
        let lane_count = cube_prep.lane_count();
        let active_raw = if is_held {
            &parsed.body.held_buffers
        } else {
            &parsed.body.streaming_buffers
        };
        let program_spec = Arc::new(composed::build_program_spec(
            &parsed.body.semantic,
            is_held,
            lane_count,
            &buf_aligns,
            &runtime_scalars,
        ));
        let active_elems: Vec<(ElemType, bool)> = active_raw
            .iter()
            .map(|&(desc_idx, writable)| (parsed.elems[desc_idx], writable))
            .collect();
        let mut narrow_mask = 0u64;
        for (pos, &(desc_idx, _)) in active_raw.iter().enumerate() {
            if pos < 64 && NarrowBindings::fits_size_bytes(memory[desc_idx].1) {
                narrow_mask |= 1u64 << pos;
            }
        }

        // For dynamic shapes (`static_sizes == false`), reuse an already-prepared
        // `PreparedComposeLaunch` ONLY when the exact physical key matches.
        let phys_key = (!is_static).then(|| ComposedPhysicalKey {
            blueprint: cube_prep.blueprint().clone(),
            program_spec: Arc::clone(&program_spec),
            active_elems,
            num_scalars: parsed.body.num_scalars,
            has_outer_rows: parsed.body.has_outer_rows,
            reduced_extent: problem.reduced_extent(),
            fp: fp_cfg,
            narrow_mask,
        });

        let prepared = if let Some(key) = &phys_key
            && let Some(reused_launcher) = bridged.composed_physical.get(key)
        {
            let prep = composed::PreparedComposedReduce::from_reused_launcher(
                reused_launcher,
                Arc::clone(&parsed.body.semantic),
                program_spec,
                &runtime_scalars,
                problem.row_count(),
                problem.reduced_extent(),
                is_held,
            )?;
            for (i, ((_, size), (elem, &min_len))) in memory
                .iter()
                .zip(parsed.elems.iter().zip(prep.min_buffer_lens()))
                .enumerate()
            {
                let len = *size as usize / elem.size();
                if len < min_len {
                    return Err(format!(
                        "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
                    ));
                }
            }
            prep
        } else {
            let mut prepared_out: Option<composed::PreparedComposedReduce> = None;
            bridged.call(stream, fp_cfg, &memory, |client, handles| {
                let buffers: Vec<(Handle, ElemType, usize)> = handles
                    .iter()
                    .zip(&parsed.elems)
                    .zip(&memory)
                    .map(|((handle, elem), (_, size))| {
                        let len = *size as usize / elem.size();
                        (handle.clone(), *elem, len)
                    })
                    .collect();
                let prep = composed::prepare_with_aligns(
                    client,
                    candidate,
                    &parsed.body,
                    &buffers,
                    &buf_aligns,
                    &runtime_scalars,
                    is_static,
                )?;
                prepared_out = Some(prep);
                Ok(())
            })?;
            let prep =
                prepared_out.ok_or_else(|| "composed prepare produced no launcher".to_string())?;
            if let Some(key) = phys_key {
                bridged
                    .composed_physical
                    .insert(key, prep.launcher().clone());
            }
            prep
        };

        let handle_id = bridged
            .prepared
            .insert(PreparedEntry::ComposedReduce(Box::new(
                PreparedComposedEntry {
                    prepared,
                    fp: fp_cfg,
                },
            )));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Launches a previously prepared bridge handle (`Reduce`, `FusedReduce`, or
/// `ComposedReduce`) with fresh runtime pointers, byte spans, canonical packed
/// scalars, and optional workspace pointers.
///
/// Resolves `handle_id` strictly BEFORE binding the stream, registering
/// external handles, or enqueueing any GPU work. Returns
/// [`BRIDGE_ERR_STALE_HANDLE`] (`2`) if `handle_id` is absent/evicted/released.
///
/// # Safety
///
/// `pointers` and `bytes` must point to `count` `u64` values each when
/// `count > 0`; `scalars` must point to `scalar_count` `i64` values when
/// `scalar_count > 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_launch_prepared(
    device_index: u32,
    stream: u64,
    handle_id: u64,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
) -> i32 {
    guarded_status(|| {
        let bridged = match device(device_index) {
            Ok(b) => b,
            Err(e) => return BridgeStatus::Error(e),
        };
        // Step 1 (pre-enqueue): resolve handle_id under read lock and clone Arc
        // BEFORE touching stream, handles, workspace, or GPU.
        let Some(entry) = bridged.prepared.get(handle_id) else {
            return BridgeStatus::StaleHandle(format!(
                "prepared handle {handle_id} is not present on cuda:{device_index}"
            ));
        };

        let count = count as usize;
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return BridgeStatus::Error("pointers or bytes pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return BridgeStatus::Error("scalars pointer is null".into());
        }

        let res = match entry.as_ref() {
            PreparedEntry::Reduce(red) => (|| -> Result<(), String> {
                if count != 2 {
                    return Err(format!(
                        "prepared reduce expects 2 buffers (input, out), got {count}"
                    ));
                }
                if scalar_count != 0 {
                    return Err(format!(
                        "prepared reduce expects 0 runtime scalars, got {scalar_count}"
                    ));
                }
                // SAFETY: caller passed `count == 2` pointers and byte lengths.
                let (in_ptr, in_bytes) = unsafe { (*pointers, *bytes) };
                let (out_ptr, out_bytes) = unsafe { (*pointers.add(1), *bytes.add(1)) };
                if in_ptr % 16 != 0 || out_ptr % 16 != 0 {
                    return Err(
                        "prepared reduce requires 16-byte aligned input and output pointers".into(),
                    );
                }
                if in_bytes < red.min_input_bytes || out_bytes < red.min_out_bytes {
                    return Err(format!(
                        "prepared reduce buffer spans ({in_bytes}, {out_bytes}) smaller than prepared ({}, {})",
                        red.min_input_bytes, red.min_out_bytes
                    ));
                }
                let has_ws =
                    red.requires_workspace || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
                if has_ws
                    && (ws_partials_ptr == 0
                        || ws_partials_bytes == 0
                        || ws_arrivals_ptr == 0
                        || ws_arrivals_bytes == 0)
                {
                    return Err("prepared reduce requires a complete workspace".into());
                }
                let mut memory = [(0u64, 0u64); 5];
                memory[0] = (in_ptr, in_bytes);
                memory[1] = (out_ptr, out_bytes);
                let mem_len = if has_ws {
                    memory[2] = (ws_partials_ptr, ws_partials_bytes);
                    memory[3] = (ws_partial_indices_ptr, ws_partial_indices_bytes);
                    memory[4] = (ws_arrivals_ptr, ws_arrivals_bytes);
                    5
                } else {
                    2
                };
                bridged.call(stream, red.fp, &memory[..mem_len], |client, handles| {
                    let ws = has_ws.then(|| ReduceWorkspace {
                        partials: handles[2].clone(),
                        partial_indices: handles[3].clone(),
                        arrivals: handles[4].clone(),
                    });
                    red.launcher
                        .launch(
                            client,
                            handles[0].clone(),
                            handles[1].clone(),
                            None,
                            ws.as_ref(),
                        )
                        .map_err(|e| format!("{e}"))
                })
            })(),
            PreparedEntry::FusedReduce(fused_entry) => (|| -> Result<(), String> {
                let elems = fused_entry.prepared.declared_elems();
                if count != elems.len() {
                    return Err(format!(
                        "prepared fused reduce: {count} buffers for {} declared",
                        elems.len()
                    ));
                }
                if scalar_count != 0 {
                    return Err(format!(
                        "prepared fused reduce expects 0 runtime scalars, got {scalar_count}"
                    ));
                }
                let has_ws = fused_entry.prepared.requires_workspace()
                    || ws_partials_bytes > 0
                    || ws_arrivals_bytes > 0;
                if has_ws
                    && (ws_partials_ptr == 0
                        || ws_partials_bytes == 0
                        || ws_arrivals_ptr == 0
                        || ws_arrivals_bytes == 0)
                {
                    return Err("prepared fused reduce requires a complete workspace".into());
                }
                let mut memory: Vec<(u64, u64)> =
                    Vec::with_capacity(count + if has_ws { 3 } else { 0 });
                for (i, elem) in elems.iter().enumerate() {
                    // SAFETY: caller passed `count == elems.len()` pointers and byte lengths.
                    let (ptr, size) = unsafe { (*pointers.add(i), *bytes.add(i)) };
                    let elem_bytes = elem.size() as u64;
                    if size % elem_bytes != 0 {
                        return Err(format!(
                            "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                        ));
                    }
                    memory.push((ptr, size));
                }
                if has_ws {
                    memory.push((ws_partials_ptr, ws_partials_bytes));
                    memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
                    memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
                }
                bridged.call(stream, fused_entry.fp, &memory, |client, handles| {
                    let buffers: Vec<(Handle, ElemType, usize)> = handles[..count]
                        .iter()
                        .zip(elems)
                        .zip(&memory[..count])
                        .map(|((handle, elem), (_, size))| {
                            let len = *size as usize / elem.size();
                            (handle.clone(), *elem, len)
                        })
                        .collect();
                    let ws = has_ws.then(|| ReduceWorkspace {
                        partials: handles[count].clone(),
                        partial_indices: handles[count + 1].clone(),
                        arrivals: handles[count + 2].clone(),
                    });
                    fused_entry.prepared.launch(client, &buffers, ws.as_ref())
                })
            })(),
            PreparedEntry::ComposedReduce(comp_entry) => (|| -> Result<(), String> {
                let elems = comp_entry.prepared.declared_elems();
                if count != elems.len() {
                    return Err(format!(
                        "prepared composed reduce: {count} buffers for {} declared",
                        elems.len()
                    ));
                }
                if scalar_count != comp_entry.prepared.num_scalars() {
                    return Err(format!(
                        "prepared composed reduce: {scalar_count} scalars for {} declared",
                        comp_entry.prepared.num_scalars()
                    ));
                }
                // SAFETY: caller passed `count` pointers/sizes and `scalar_count` scalars.
                let runtime_scalars: &[i64] = if scalar_count == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(scalars, scalar_count) }
                };
                let mut memory: Vec<(u64, u64)> = Vec::with_capacity(count);
                let mut buf_aligns: Vec<usize> = Vec::with_capacity(count);
                for (i, elem) in elems.iter().enumerate() {
                    let (ptr, size) = unsafe { (*pointers.add(i), *bytes.add(i)) };
                    let elem_bytes = elem.size() as u64;
                    if size % elem_bytes != 0 {
                        return Err(format!(
                            "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                        ));
                    }
                    memory.push((ptr, size));
                    buf_aligns.push(ptr_align(ptr));
                }
                bridged.call(stream, comp_entry.fp, &memory, |client, handles| {
                    let buffers: Vec<(Handle, ElemType, usize)> = handles
                        .iter()
                        .zip(elems)
                        .zip(&memory)
                        .map(|((handle, elem), (_, size))| {
                            let len = *size as usize / elem.size();
                            (handle.clone(), *elem, len)
                        })
                        .collect();
                    comp_entry
                        .prepared
                        .launch(client, &buffers, &buf_aligns, runtime_scalars)
                })
            })(),
        };
        match res {
            Ok(()) => BridgeStatus::Ok,
            Err(e) => BridgeStatus::Error(e),
        }
    })
}

/// Releases a prepared handle from `device_index`'s bounded handle table.
///
/// Idempotent: releasing an already-evicted or unknown handle succeeds (`0`).
/// Active launches holding an `Arc<PreparedEntry>` and captured CUDA graphs
/// are unaffected.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_release_prepared(device_index: u32, handle_id: u64) -> i32 {
    guarded(|| {
        if let Some(bridged) = DEVICES.get(device_index as usize).and_then(OnceLock::get) {
            let _ = bridged.prepared.remove(handle_id);
        }
        Ok(())
    })
}

/// Returns the current number of live entries in `device_index`'s bounded
/// prepared handle table (or `0` if the device is not yet initialized; `-1` if
/// `device_index` is out of range).
#[unsafe(no_mangle)]
pub extern "C" fn bridge_prepared_count(device_index: u32) -> i64 {
    let Some(slot) = DEVICES.get(device_index as usize) else {
        return -1;
    };
    match slot.get() {
        Some(bridged) => bridged.prepared.len() as i64,
        None => 0,
    }
}

/// Returns the authoritative Rust static dtype-fact table as a newly allocated
/// JSON array string in `*out_json` (free with [`bridge_free_string`]).
///
/// Pure read-only query; does not require CUDA initialization.
///
/// # Safety
///
/// `out_json` must be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_dtype_facts_json(out_json: *mut *mut c_char) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let payload = cubecl_stage0::replay::dtype_facts_json();
        let cstr = CString::new(payload).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

#[cfg(test)]
mod prepared_tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use serde_json::json;
    use std::collections::HashSet;
    use std::sync::Barrier;

    fn test_client() -> Client {
        assert_eq!(bridge_init(0), 0);
        device(0).expect("bridged device 0").client.clone()
    }

    fn dummy_reduce_entry(client: &Client) -> PreparedEntry {
        let hw = Hardware::from_client(client);
        let shape = [4usize, 64];
        let out_shape = [4usize, 1];
        let f32_e = ElemType::Float(FloatKind::F32);
        let elements = ReduceElements {
            input: f32_e,
            accumulator: f32_e,
            out: f32_e,
        };
        let cand = ReduceCandidate::list(&hw)
            .into_iter()
            .find(|c| c.name().starts_with("unit-direct-reduce"))
            .expect("unit-direct-reduce candidate");
        let x = client.empty(4 * 64 * 4);
        let y = client.empty(4 * 4);
        let tensors = ReduceTensors::new(
            client,
            unsafe { TensorBinding::from_raw_parts(x, [64, 1].into(), shape.into()) },
            unsafe { TensorBinding::from_raw_parts(y, [1, 1].into(), out_shape.into()) },
            1,
            ReduceOperation::Sum,
            elements,
        )
        .expect("ReduceTensors::new");
        let launcher = cand.prepare_launch(&tensors).expect("prepare_launch");
        PreparedEntry::Reduce(PreparedReduceEntry {
            launcher,
            fp: FpCompilation::default(),
            min_input_bytes: 4 * 64 * 4,
            min_out_bytes: 4 * 4,
            requires_workspace: false,
        })
    }

    #[test]
    fn prepared_table_fifo_eviction_monotonic_ids_and_active_arc_survival() {
        let client = test_client();
        let cap = 4usize;
        let table = PreparedTable::new(cap);
        assert_eq!(table.len(), 0);
        assert!(table.get(0).is_none());

        let mut ids = Vec::new();
        for _ in 0..cap {
            ids.push(table.insert(dummy_reduce_entry(&client)));
        }
        assert_eq!(table.len(), cap);
        // Strictly monotonic, non-zero, unique IDs.
        let unique: HashSet<u64> = ids.iter().copied().collect();
        assert_eq!(unique.len(), cap);
        assert!(ids.windows(2).all(|w| w[0] > 0 && w[1] > w[0]));

        // Hold an Arc simulating an in-flight launch on the oldest handle.
        let inflight = table.get(ids[0]).expect("oldest handle present");
        let evicted_id = ids[0];

        // Inserting a 5th entry must evict the oldest handle from the table,
        // while `inflight` stays valid and keeps its Arc alive.
        let id5 = table.insert(dummy_reduce_entry(&client));
        assert_eq!(table.len(), cap);
        assert!(id5 > *ids.last().unwrap());
        assert!(table.get(evicted_id).is_none(), "oldest handle evicted");
        assert!(table.get(id5).is_some());
        assert_eq!(Arc::strong_count(&inflight), 1);
        drop(inflight);

        // Explicit release is idempotent and never reuses released IDs.
        assert!(table.remove(ids[1]));
        assert!(!table.remove(ids[1]));
        assert!(table.get(ids[1]).is_none());
        let id6 = table.insert(dummy_reduce_entry(&client));
        assert!(id6 > id5);
    }

    #[test]
    fn prepared_table_concurrent_eviction_during_active_reads() {
        let client = test_client();
        let table = Arc::new(PreparedTable::new(8));
        let initial: Vec<u64> = (0..8)
            .map(|_| table.insert(dummy_reduce_entry(&client)))
            .collect();
        let start = Arc::new(Barrier::new(5));

        let mut threads = Vec::new();
        // 4 concurrent readers resolving & holding Arcs while a writer churns/evicts.
        for t in 0..4 {
            let table = Arc::clone(&table);
            let start = Arc::clone(&start);
            let initial = initial.clone();
            threads.push(std::thread::spawn(move || {
                start.wait();
                let mut hits = 0usize;
                for iter in 0..200 {
                    let id = initial[(iter + t) % initial.len()];
                    if let Some(arc) = table.get(id) {
                        hits += 1;
                        // Simulate holding entry across launch.
                        std::hint::black_box(&*arc);
                    }
                }
                hits
            }));
        }
        // 1 writer evicting and releasing concurrently.
        let writer = {
            let table = Arc::clone(&table);
            let start = Arc::clone(&start);
            std::thread::spawn(move || {
                start.wait();
                for _ in 0..24 {
                    let id = table.insert(dummy_reduce_entry(&client));
                    if id.is_multiple_of(3) {
                        let _ = table.remove(id);
                    }
                }
            })
        };
        writer.join().expect("writer thread");
        for th in threads {
            let _ = th.join().expect("reader thread");
        }
        assert!(table.len() <= 8);
    }

    #[test]
    fn bridge_launch_prepared_returns_stale_handle_pre_enqueue() {
        // Initialize device 0 without installing allocator/stream: stale handle
        // check MUST fire before stream binding or allocator access.
        assert_eq!(bridge_init(0), 0);
        let code = unsafe {
            bridge_launch_prepared(
                0,
                0,
                999_999_999,
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(code, BRIDGE_ERR_STALE_HANDLE);
        let msg = unsafe { CStr::from_ptr(bridge_last_error()) }
            .to_str()
            .unwrap_or("");
        assert!(msg.contains("not present"), "unexpected error: {msg}");
        // Releasing an unknown handle is idempotent.
        assert_eq!(bridge_release_prepared(0, 999_999_999), 0);
    }

    #[test]
    fn prepared_composed_welford_and_fused_match_unprepared_and_enforce_abi() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let f32_e = ElemType::Float(FloatKind::F32);

        // 1. Real recorded dynamic-M Welford LayerNorm descriptor (with eps scalar slot 1).
        let welford_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "constant", "value": 256},
            "scalars": [
                {"id": 0, "name": "s0", "dtype": "int64", "positive": true},
                {"id": 1, "name": "eps", "dtype": "float64", "positive": false}
            ],
            "buffers": [
                {
                    "dtype": "float32", "access": "read",
                    "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 256}],
                    "stride": [{"op": "constant", "value": 256}, {"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0}
                },
                {
                    "dtype": "float32", "access": "write",
                    "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 256}],
                    "stride": [{"op": "constant", "value": 256}, {"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0}
                },
                {
                    "dtype": "float32", "access": "write",
                    "size": [{"op": "scalar", "slot": 0}],
                    "stride": [{"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0}
                }
            ],
            "ops": [
                {
                    "id": "x", "op": "load", "args": [], "buffer": 0,
                    "dtype": "float32", "semantic_dtype": "float32",
                    "index": {
                        "op": "add",
                        "args": [
                            {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 256}]},
                            {"op": "reduction"}
                        ]
                    }
                },
                {
                    "id": "w", "op": "reduction", "reduction_type": "welford_reduce",
                    "dtype": "float32", "semantic_dtype": "float32",
                    "source_dtype": "float32", "accumulator_dtype": "float32",
                    "args": ["x"]
                },
                {"id": "mean", "op": "reduction_component", "index": 0, "dtype": "float32", "semantic_dtype": "float32", "args": ["w"]},
                {"id": "m2", "op": "reduction_component", "index": 1, "dtype": "float32", "semantic_dtype": "float32", "args": ["w"]},
                {"id": "inv_n", "op": "constant", "value": 1.0 / 256.0, "dtype": "float32", "semantic_dtype": "float32", "args": []},
                {"id": "var", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["m2", "inv_n"]},
                {"id": "eps64", "op": "scalar_value", "slot": 1, "dtype": "float64", "semantic_dtype": "float64", "args": []},
                {"id": "eps32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["eps64"]},
                {"id": "var_eps", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["var", "eps32"]},
                {"id": "rstd", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["var_eps"]},
                {
                    "id": "st_mean", "op": "store", "buffer": 2, "iteration_scope": "outer",
                    "dtype": "float32", "semantic_dtype": "float32",
                    "index": {"op": "linear"}, "args": ["mean"]
                },
                {"id": "centered", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "mean"]},
                {"id": "y", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["centered", "rstd"]},
                {
                    "id": "st_y", "op": "store", "buffer": 1, "iteration_scope": "reduction",
                    "dtype": "float32", "semantic_dtype": "float32",
                    "index": {
                        "op": "add",
                        "args": [
                            {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 256}]},
                            {"op": "reduction"}
                        ]
                    },
                    "args": ["y"]
                }
            ]
        });

        let layout_for = |m: usize| {
            json!({
                "outer": {"dims": [m], "strides": [256]},
                "reduction": {"dims": [256], "strides": [1]}
            })
        };
        let desc_str = welford_desc.to_string();
        let parsed16 = parsed_composed(&desc_str, &layout_for(16).to_string()).unwrap();
        let parsed37 = parsed_composed(&desc_str, &layout_for(37).to_string()).unwrap();
        // Verify semantic Arc reuse across unseen dynamic M layouts!
        assert!(
            Arc::ptr_eq(&parsed16.body.semantic, &parsed37.body.semantic),
            "different dynamic M layouts must share immutable ComposedSemantic Arc"
        );

        let selected = ComposeCandidate::select_by_rule(&hw, &parsed16.body.problem())
            .expect("selected candidate");
        let cand = ComposeCandidate::list(&hw)
            .into_iter()
            .find(|c| c.name() == selected)
            .expect("candidate exists");

        let init_x = client.empty(16 * 256 * 4);
        let init_y = client.empty(16 * 256 * 4);
        let init_m = client.empty(16 * 4);
        let init_bufs = vec![
            (init_x, f32_e, 16 * 256),
            (init_y, f32_e, 16 * 256),
            (init_m, f32_e, 16),
        ];
        let eps_bits = (1e-5_f64).to_bits() as i64;
        let prepared = composed::prepare_with_aligns(
            &client,
            &cand,
            &parsed16.body,
            &init_bufs,
            &[16, 16, 16],
            &[16, eps_bits],
            false,
        )
        .expect("prepare_with_aligns succeeds");

        // Launch across varying rows AND varying runtime eps scalar; verify bit-for-bit match!
        for (rows, eps) in [(16usize, 1e-5_f64), (37usize, 1e-3_f64)] {
            let eps_i64 = eps.to_bits() as i64;
            let data: Vec<f32> = (0..rows * 256)
                .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.25)
                .collect();
            let x_prep = client.create_from_slice(f32::as_bytes(&data));
            let y_prep = client.empty(rows * 256 * 4);
            let m_prep = client.empty(rows * 4);
            let prep_bufs = vec![
                (x_prep, f32_e, rows * 256),
                (y_prep.clone(), f32_e, rows * 256),
                (m_prep.clone(), f32_e, rows),
            ];
            prepared
                .launch(&client, &prep_bufs, &[16, 16, 16], &[rows as i64, eps_i64])
                .expect("prepared launch succeeds");
            let got_y = f32::from_bytes(&client.read_one(y_prep).unwrap()).to_vec();
            let got_m = f32::from_bytes(&client.read_one(m_prep).unwrap()).to_vec();

            let parsed_ref = parsed_composed(&desc_str, &layout_for(rows).to_string()).unwrap();
            let x_ref = client.create_from_slice(f32::as_bytes(&data));
            let y_ref = client.empty(rows * 256 * 4);
            let m_ref = client.empty(rows * 4);
            let ref_bufs = vec![
                (x_ref, f32_e, rows * 256),
                (y_ref.clone(), f32_e, rows * 256),
                (m_ref.clone(), f32_e, rows),
            ];
            composed::launch_with_aligns(
                &client,
                &cand,
                &parsed_ref.body,
                &ref_bufs,
                &[16, 16, 16],
                &[rows as i64, eps_i64],
            )
            .expect("unprepared launch succeeds");
            let ref_y = f32::from_bytes(&client.read_one(y_ref).unwrap()).to_vec();
            let ref_m = f32::from_bytes(&client.read_one(m_ref).unwrap()).to_vec();
            assert_eq!(
                got_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Welford composed y mismatch for rows={rows}, eps={eps}"
            );
            assert_eq!(
                got_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Welford composed mean mismatch for rows={rows}, eps={eps}"
            );
        }

        // ABI enforcement: lowered pointer alignment (4 B into 16 B vec4 prepared entry),
        // `has_outer_rows` flip (M=1 into M>1 prepared entry), and `static_sizes=true`
        // changed rows must all be refused pre-enqueue.
        let bad_bufs = vec![
            (client.empty(16 * 256 * 4), f32_e, 16 * 256),
            (client.empty(16 * 256 * 4), f32_e, 16 * 256),
            (client.empty(16 * 4), f32_e, 16),
        ];
        let err = prepared
            .launch(&client, &bad_bufs, &[4, 16, 16], &[16, eps_bits])
            .expect_err("misaligned buffer into vec4 prepared entry must be refused");
        assert!(err.contains("alignment"), "unexpected error: {err}");

        let err_m1 = prepared
            .launch(&client, &bad_bufs, &[16, 16, 16], &[1, eps_bits])
            .expect_err("has_outer_rows flip (M=1 into M>1) must be refused");
        assert!(
            err_m1.contains("has_outer_rows"),
            "unexpected error: {err_m1}"
        );

        let undersized_bufs = vec![
            (bad_bufs[0].0.clone(), ElemType::Float(FloatKind::F32), 512),
            bad_bufs[1].clone(),
            bad_bufs[2].clone(),
        ];
        let err_small = prepared
            .launch(&client, &undersized_bufs, &[16, 16, 16], &[16, eps_bits])
            .expect_err("undersized buffer at prepared rows must be refused");
        assert!(
            err_small.contains("too small"),
            "unexpected error: {err_small}"
        );

        let err_small_dyn = prepared
            .launch(&client, &bad_bufs, &[16, 16, 16], &[37, eps_bits])
            .expect_err("undersized buffer at larger dynamic rows must be refused");
        assert!(
            err_small_dyn.contains("too small"),
            "unexpected error: {err_small_dyn}"
        );

        let prepared_static = composed::prepare_with_aligns(
            &client,
            &cand,
            &parsed16.body,
            &bad_bufs,
            &[16, 16, 16],
            &[16, eps_bits],
            true,
        )
        .expect("static prepare_with_aligns succeeds");
        let err_static = prepared_static
            .launch(&client, &bad_bufs, &[16, 16, 16], &[32, eps_bits])
            .expect_err("static_sizes prepared entry must refuse changed rows");
        assert!(
            err_static.contains("static_sizes"),
            "unexpected error: {err_static}"
        );

        // 2. Recorded fused prologue+epilogue reduction with an aliased buffer
        //    (buffer 2 read in prologue AND read in epilogue -> BufferArg::alias)
        //    matches unprepared bit-for-bit and refuses undersized buffers.
        let fused_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 8},
            "outer": {"op": "constant", "value": 8},
            "reduction_extent": {"op": "constant", "value": 128},
            "scalars": [],
            "buffers": [
                {
                    "dtype": "float32", "access": "read",
                    "size": [{"op": "constant", "value": 8}, {"op": "constant", "value": 128}],
                    "stride": [{"op": "constant", "value": 128}, {"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0}
                },
                {
                    "dtype": "float32", "access": "read",
                    "size": [{"op": "constant", "value": 8}],
                    "stride": [{"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0}
                },
                {
                    "dtype": "float32", "access": "write",
                    "size": [{"op": "constant", "value": 8}],
                    "stride": [{"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0}
                }
            ],
            "ops": [
                {
                    "id": "x", "op": "load", "args": [], "buffer": 0,
                    "dtype": "float32", "semantic_dtype": "float32",
                    "index": {
                        "op": "add",
                        "args": [
                            {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 128}]},
                            {"op": "reduction"}
                        ]
                    }
                },
                {
                    "id": "b", "op": "load", "args": [], "buffer": 1,
                    "dtype": "float32", "semantic_dtype": "float32",
                    "index": {"op": "linear"}
                },
                {"id": "xb", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "b"]},
                {
                    "id": "s", "op": "reduction", "reduction_type": "sum",
                    "dtype": "float32", "semantic_dtype": "float32",
                    "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["xb"]
                },
                {"id": "y", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "b"]},
                {
                    "id": "st", "op": "store", "buffer": 2, "iteration_scope": "outer",
                    "dtype": "float32", "semantic_dtype": "float32",
                    "index": {"op": "linear"}, "args": ["y"]
                }
            ]
        });
        let fused_layout = json!({
            "outer": {"dims": [8], "strides": [128]},
            "reduction": {"dims": [128], "strides": [1]}
        });
        let f_body = fused::FusedBody::new(&fused_desc, &fused_layout).unwrap();
        let f_elems = fused::elements(&fused_desc, &f_body).unwrap();
        let f_cand = ReduceCandidate::list(&hw)
            .into_iter()
            .find(|c| c.name().starts_with("plane-shuffle-reduce") && !c.is_atomic())
            .expect("plane-shuffle candidate");
        let f_init = vec![
            (client.empty(8 * 128 * 4), f32_e, 8 * 128),
            (client.empty(8 * 4), f32_e, 8),
            (client.empty(8 * 4), f32_e, 8),
        ];
        let f_prep = fused::prepare(
            &client,
            &f_cand,
            &f_body,
            f_elems,
            vec![f32_e, f32_e, f32_e],
            &f_init,
            None,
        )
        .expect("fused prepare succeeds");

        let f_data: Vec<f32> = (0..8 * 128)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.3)
            .collect();
        let f_bias: Vec<f32> = (0..8).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let fx_p = client.create_from_slice(f32::as_bytes(&f_data));
        let fb_p = client.create_from_slice(f32::as_bytes(&f_bias));
        let fy_p = client.empty(8 * 4);
        f_prep
            .launch(
                &client,
                &[
                    (fx_p, f32_e, 8 * 128),
                    (fb_p.clone(), f32_e, 8),
                    (fy_p.clone(), f32_e, 8),
                ],
                None,
            )
            .expect("fused prepared launch succeeds");
        let got_f = f32::from_bytes(&client.read_one(fy_p).unwrap()).to_vec();

        // Undersized buffer must be refused cleanly by PreparedFusedReduce::launch.
        let err_small = f_prep
            .launch(
                &client,
                &[
                    (client.empty(16), f32_e, 4),
                    (fb_p, f32_e, 8),
                    (client.empty(8 * 4), f32_e, 8),
                ],
                None,
            )
            .expect_err("undersized fused buffer must be refused");
        assert!(
            err_small.contains("prepared minimum"),
            "unexpected error: {err_small}"
        );

        let fx_r = client.create_from_slice(f32::as_bytes(&f_data));
        let fb_r = client.create_from_slice(f32::as_bytes(&f_bias));
        let fy_r = client.empty(8 * 4);
        fused::launch(
            &client,
            &f_cand,
            f_body,
            f_elems,
            &[
                (fx_r, f32_e, 8 * 128),
                (fb_r, f32_e, 8),
                (fy_r.clone(), f32_e, 8),
            ],
            None,
        )
        .expect("fused unprepared launch succeeds");
        let ref_f = f32::from_bytes(&client.read_one(fy_r).unwrap()).to_vec();
        assert_eq!(
            got_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused prepared launch mismatch vs unprepared"
        );
    }
}
