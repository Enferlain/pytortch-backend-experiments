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
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::server::{Handle, StreamAllocator};
use cubecl::tile::Geometry;
use cubecl::{CompilationObserver, FpCompilation, with_fp_compilation, with_static_sizes};
use cubecl_common::device::Device as _;
use cubecl_environment::stream::StreamId;
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::{ComposeCandidate, ComposePrepared};
use cubek_reduce::kernels::{
    ReduceCandidate, ReduceElements, ReducePrepared, ReduceRoutineProblem, ReduceTensors,
    ReduceWorkspace,
};
use cubek_std::Hardware;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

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

/// Runs `f`, turning an error or a panic into a nonzero return and the
/// thread's last error, with the thread's CUDA context as it found it.
fn guarded(f: impl FnOnce() -> Result<(), String>) -> i32 {
    let _context = ContextGuard::new();
    let message = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return 0,
        Ok(Err(message)) => message,
        Err(panic) => panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic".into()),
    };
    LAST_ERROR
        .with(|e| *e.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap_or_default());
    1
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

/// A device's client, its generic CubeK reduce and composed-reduce candidates,
/// the ids its bound streams were given, and the handles registered for external memory.
struct Bridged {
    index: u32,
    client: Client,
    candidates: Vec<ReduceCandidate>,
    candidate_by_name: HashMap<String, usize>,
    composed_candidates: Vec<ComposeCandidate>,
    composed_candidate_by_name: HashMap<String, usize>,
    streams: RwLock<HashMap<u64, StreamId>>,
    handles: Mutex<HashMap<(u64, u64, u64), Handle>>,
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
        .map(|(i, c)| (c.name().clone(), i))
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
        handles: Mutex::new(HashMap::new()),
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
        let mut cache = self.handles.lock().map_err(|e| e.to_string())?;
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
        if let Ok(mut cache) = self.handles.lock() {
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
        false,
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
                    ReduceTensors::new(client, input, output, axis, ReduceOperation::Sum, elements);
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

type ComposedCache = RwLock<HashMap<String, HashMap<String, Arc<ParsedComposed>>>>;

static COMPOSED_CACHE: OnceLock<ComposedCache> = OnceLock::new();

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
    let descriptor: Value =
        serde_json::from_str(desc_str).map_err(|e| format!("descriptor: {e}"))?;
    let layout: Value = serde_json::from_str(layout_str).map_err(|e| format!("layout: {e}"))?;
    let body = composed::ComposedBody::new(&descriptor, &layout).map_err(|e| e.to_string())?;
    let declared = descriptor["buffers"].as_array().ok_or("buffers missing")?;
    let elems = declared
        .iter()
        .map(|b| {
            cubecl_stage0::replay::elem(b["dtype"].as_str().unwrap_or_default())
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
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
