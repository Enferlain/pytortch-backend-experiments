//! C FFI boundary plumbing: error handling, CUDA context guard, allocator/observer callbacks, and marshaling helpers.

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::server::StreamAllocator;
use cubecl::{CompilationObserver, FpCompilation};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// FFI return code when `bridge_launch_prepared` receives a handle ID that has
/// been evicted, released, or never prepared on the target device.
///
/// Returned strictly pre-enqueue (before binding the stream, registering
/// handles, allocating workspace, or submitting any GPU work), so callers may
/// transparently re-prepare and retry exactly once on this code alone.
pub const BRIDGE_ERR_STALE_HANDLE: i32 = 2;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Restores the calling thread's CUDA context when dropped, as PyTorch's
/// `CUDAGuard` restores its device: CubeCL makes its device's context current
/// on the thread that runs its server, which with the calling-thread transport
/// is the caller's.
pub(crate) struct ContextGuard(Option<cudarc::driver::sys::CUcontext>);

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

pub(crate) enum BridgeStatus {
    Ok,
    Error(String),
    StaleHandle(String),
}

/// Runs `f`, turning an error, stale handle, or panic into a nonzero return and
/// the thread's last error, with the thread's CUDA context as it found it.
pub(crate) fn guarded_status(f: impl FnOnce() -> BridgeStatus) -> i32 {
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
pub(crate) fn guarded(f: impl FnOnce() -> Result<(), String>) -> i32 {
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
pub(crate) struct Callbacks {
    pub(crate) allocate: AllocateFn,
    pub(crate) free: FreeFn,
}

/// The caller's allocator, for one device's streams.
pub(crate) struct CallerAllocator {
    pub(crate) callbacks: Callbacks,
    pub(crate) device: u32,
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

pub(crate) struct CallerObserver(pub(crate) CompiledFn);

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

/// The floating-point settings a launch is compiled with: each of
/// `contraction` and `precise_division` is 0 (off), 1 (on) or -1 (NVRTC's
/// default).
pub(crate) fn fp(contraction: i32, precise_division: i32) -> FpCompilation {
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

pub(crate) unsafe fn read_cstr(ptr: *const c_char, label: &str) -> Result<&str, String> {
    if ptr.is_null() {
        return Err(format!("{label} pointer is null"));
    }
    // SAFETY: caller guarantees `ptr` is a NUL-terminated UTF-8 C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("{label}: {e}"))
}

pub(crate) fn parse_elem(ptr: *const c_char, label: &str) -> Result<ElemType, String> {
    // SAFETY: forwarded from C ABI caller.
    let name = unsafe { read_cstr(ptr, label)? };
    cubecl_torch_compiler::replay::elem(name).map_err(|e| format!("{label} {name:?}: {e}"))
}

pub(crate) fn cube_count_json(count: &CubeCount) -> Value {
    match count {
        CubeCount::Static(x, y, z) => json!([x, y, z]),
        CubeCount::Dynamic(_) => json!(null),
    }
}

pub(crate) fn ptr_align(ptr: u64) -> usize {
    if ptr == 0 {
        16
    } else {
        ptr.isolate_lowest_one().min(16) as usize
    }
}
