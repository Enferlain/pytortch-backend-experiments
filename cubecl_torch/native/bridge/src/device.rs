//! Per-device CubeCL client registry, stream binding, handle registration, and allocator/observer FFI setup.

use crate::cache::{
    ComposedPhysicalCache, HANDLE_CACHE, MAX_COMPOSED_PHYSICAL_CACHE, MAX_PREPARED_HANDLES,
    PreparedTable,
};
use crate::ffi::{
    AllocateFn, Callbacks, CallerAllocator, CallerObserver, CompiledFn, FreeFn, guarded,
};
use cubecl::cuda::CudaDevice;
use cubecl::device_handle::{Transport, set_transport};
use cubecl::prelude::*;
use cubecl::server::{Handle, StreamAllocator};
use cubecl_common::device::Device as _;
use cubecl_environment::stream::StreamId;
use cubek_convolution::kernels::tiled::CubeStagedConvCandidate;
use cubek_matmul::kernels::{MatmulCandidate, MatmulRace};
use cubek_reduce::compose::ComposeCandidate;
use cubek_reduce::kernels::ReduceCandidate;
use cubek_std::Hardware;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Per-bound-stream state: its CubeCL [`StreamId`] and its own handle cache so
/// external pointer registration/lookup on one stream never contends with
/// concurrent launches on other streams.
pub(crate) struct BoundStream {
    pub(crate) id: StreamId,
    handles: RwLock<HashMap<(u64, u64), Handle>>,
}

/// A device's client, its generic CubeK reduce and composed-reduce candidates,
/// the bound streams with per-stream external handle caches, and its bounded
/// prepared-launch state.
pub(crate) struct Bridged {
    pub(crate) index: u32,
    pub(crate) client: Client,
    pub(crate) hw: Hardware,
    pub(crate) candidates: Vec<ReduceCandidate>,
    pub(crate) candidate_by_name: HashMap<String, usize>,
    pub(crate) composed_candidates: Vec<ComposeCandidate>,
    pub(crate) composed_candidate_by_name: HashMap<String, usize>,
    pub(crate) matmul_many_rows: Vec<MatmulCandidate>,
    pub(crate) matmul_few_rows: Vec<MatmulCandidate>,
    pub(crate) matmul_by_name: HashMap<String, MatmulCandidate>,
    pub(crate) conv_candidates: Vec<CubeStagedConvCandidate>,
    pub(crate) conv_by_name: HashMap<String, CubeStagedConvCandidate>,
    pub(crate) streams: RwLock<HashMap<u64, Arc<BoundStream>>>,
    pub(crate) prepared: PreparedTable,
    pub(crate) composed_physical: ComposedPhysicalCache,
}

static CALLBACKS: OnceLock<Callbacks> = OnceLock::new();
const MAX_DEVICES: usize = 64;
pub(crate) static DEVICES: [OnceLock<Bridged>; MAX_DEVICES] =
    [const { OnceLock::new() }; MAX_DEVICES];
static DEVICE_INIT: Mutex<()> = Mutex::new(());

pub(crate) fn device(index: u32) -> Result<&'static Bridged, String> {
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
    let matmul_many_rows = MatmulCandidate::list_for(&hw, MatmulRace::ManyRows);
    let matmul_few_rows = MatmulCandidate::list_for(&hw, MatmulRace::FewRows);
    let mut matmul_by_name = HashMap::new();
    for c in matmul_many_rows.iter().chain(matmul_few_rows.iter()) {
        matmul_by_name.entry(c.name()).or_insert_with(|| c.clone());
    }
    let conv_candidates = CubeStagedConvCandidate::list(&hw);
    let mut conv_by_name = HashMap::new();
    for c in &conv_candidates {
        conv_by_name
            .entry(c.settings().to_string())
            .or_insert_with(|| c.clone());
    }
    let _ = slot.set(Bridged {
        index,
        client,
        hw,
        candidates,
        candidate_by_name,
        composed_candidates,
        composed_candidate_by_name,
        matmul_many_rows,
        matmul_few_rows,
        matmul_by_name,
        conv_candidates,
        conv_by_name,
        streams: RwLock::new(HashMap::new()),
        prepared: PreparedTable::new(MAX_PREPARED_HANDLES),
        composed_physical: ComposedPhysicalCache::new(MAX_COMPOSED_PHYSICAL_CACHE),
    });
    Ok(slot.get().expect("set above"))
}

impl Bridged {
    /// Looks up a [`ReduceCandidate`] by its opaque CubeK name.
    pub(crate) fn candidate(&self, name: &str) -> Result<&ReduceCandidate, String> {
        let &idx = self
            .candidate_by_name
            .get(name)
            .ok_or_else(|| format!("unknown cubek reduce candidate {name:?}"))?;
        Ok(&self.candidates[idx])
    }

    /// Looks up a [`ComposeCandidate`] by its opaque CubeK name.
    pub(crate) fn composed_candidate(&self, name: &str) -> Result<&ComposeCandidate, String> {
        let &idx = self
            .composed_candidate_by_name
            .get(name)
            .ok_or_else(|| format!("unknown cubek composed reduce candidate {name:?}"))?;
        Ok(&self.composed_candidates[idx])
    }

    /// Looks up a [`MatmulCandidate`] by its opaque CubeK name.
    pub(crate) fn matmul_candidate(&self, name: &str) -> Result<&MatmulCandidate, String> {
        self.matmul_by_name
            .get(name)
            .ok_or_else(|| format!("unknown cubek matmul candidate {name:?}"))
    }

    /// Looks up a [`CubeStagedConvCandidate`] by its settings name.
    pub(crate) fn conv_candidate(&self, name: &str) -> Result<&CubeStagedConvCandidate, String> {
        self.conv_by_name
            .get(name)
            .ok_or_else(|| format!("unknown cubek conv candidate {name:?}"))
    }

    /// The bound stream entry for `stream`, bound on first use with the caller's allocator.
    pub(crate) fn bound_stream(&self, stream: u64) -> Result<Arc<BoundStream>, String> {
        if let Some(bound) = self.streams.read().map_err(|e| e.to_string())?.get(&stream) {
            return Ok(Arc::clone(bound));
        }
        let mut streams = self.streams.write().map_err(|e| e.to_string())?;
        if let Some(bound) = streams.get(&stream) {
            return Ok(Arc::clone(bound));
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
        let bound = Arc::new(BoundStream {
            id,
            handles: RwLock::new(HashMap::new()),
        });
        streams.insert(stream, Arc::clone(&bound));
        Ok(bound)
    }

    /// The handles for `memory` on `bound`, registered as needed, and those
    /// registered for this call only (the cache is full), to release after it.
    pub(crate) fn handles(
        &self,
        bound: &BoundStream,
        memory: &[(u64, u64)],
    ) -> Result<(Vec<Handle>, Vec<Handle>), String> {
        // Fast path: single-pass per-stream read-only lookup when every handle is cached.
        {
            let cache = bound.handles.read().map_err(|e| e.to_string())?;
            if let Some(handles) = memory
                .iter()
                .map(|&(ptr, bytes)| cache.get(&(ptr, bytes)).cloned())
                .collect::<Option<Vec<_>>>()
            {
                return Ok((handles, Vec::new()));
            }
        }
        let mut cache = bound.handles.write().map_err(|e| e.to_string())?;
        let (mut handles, mut temporary) = (Vec::with_capacity(memory.len()), Vec::new());
        for &(ptr, bytes) in memory {
            if let Some(handle) = cache.get(&(ptr, bytes)) {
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
                cache.insert((ptr, bytes), handle.clone());
            } else {
                temporary.push(handle.clone());
            }
            handles.push(handle);
        }
        Ok((handles, temporary))
    }

    /// Releases the handles of `memory` on `bound`, after a failed call, so no
    /// failure claim outlives it. Another thread's call on the same stream
    /// with the same memory, at the same moment, then fails too.
    pub(crate) fn forget(&self, bound: &BoundStream, memory: &[(u64, u64)]) {
        if let Ok(mut cache) = bound.handles.write() {
            for &(ptr, bytes) in memory {
                if let Some(handle) = cache.remove(&(ptr, bytes)) {
                    let _ = self.client.unregister_external(handle);
                }
            }
        }
    }

    /// Runs `f` on `stream` with `fp`, borrowing each `(ptr, bytes)` in
    /// `memory` as a handle for the call.
    pub(crate) fn call(
        &self,
        stream: u64,
        fp: FpCompilation,
        memory: &[(u64, u64)],
        f: impl FnOnce(&Client, &[Handle]) -> Result<(), String>,
    ) -> Result<(), String> {
        let bound = self.bound_stream(stream)?;
        bound.id.executes(|| {
            let client = &self.client;
            let (handles, temporary) = self.handles(&bound, memory)?;
            let result = with_fp_compilation(fp, || f(client, &handles))
                // A launch that failed to enqueue claims what it was given
                // instead of returning an error: ask, so it is raised here.
                .and_then(|()| client.check(&handles).map_err(|e| e.to_string()));
            for handle in temporary {
                let _ = client.unregister_external(handle);
            }
            if result.is_err() {
                self.forget(&bound, memory);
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
