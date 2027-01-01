//! Running on streams and memory a caller owns: with the calling-thread
//! transport, a launch issued under a bound stream's id has reached that stream
//! when it returns, so the caller's own work on the stream, before and after
//! it, is ordered around it with no synchronization through the client.
//!
//! The caller's side uses the driver directly: its own streams, allocations,
//! copies and synchronizations, none of which go through `CubeCL`.

use cubecl_common::device::Device;
use cubecl_common::device_handle::{Transport, set_transport};
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cuda::{CudaDevice, CudaRuntime};
use cubecl_server::runtime::Runtime;
use cudarc::driver::result;
use cudarc::driver::sys::CUstream;
use std::sync::OnceLock;

#[cube(launch)]
fn add_one(input: &[u32], out: &mut [u32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1u32;
    }
}

const N: usize = 1 << 20;

/// The client, on the calling-thread transport chosen before it exists, and
/// the driver context the caller's own work runs in.
fn setup() -> (Client, std::sync::Arc<cudarc::driver::CudaContext>) {
    static CONTEXT: OnceLock<std::sync::Arc<cudarc::driver::CudaContext>> = OnceLock::new();
    let context = CONTEXT
        .get_or_init(|| {
            set_transport(CudaDevice::default().to_id(), Transport::CallingThread).unwrap();
            cudarc::driver::CudaContext::new(0).unwrap()
        })
        .clone();
    context.bind_to_thread().unwrap();
    (CudaRuntime::client(&CudaDevice::default()), context)
}

struct Owned {
    stream: CUstream,
    input: u64,
    output: u64,
}

// SAFETY: `CUstream` is a driver handle valid from any thread in the context,
// and tests synchronize before releasing.
unsafe impl Send for Owned {}
unsafe impl Sync for Owned {}

impl Owned {
    fn new() -> Self {
        let stream = result::stream::create(result::stream::StreamKind::NonBlocking).unwrap();
        // SAFETY: a context is current (`setup`); sizes are nonzero.
        unsafe {
            Self {
                stream,
                input: result::malloc_sync(N * 4).unwrap(),
                output: result::malloc_sync(N * 4).unwrap(),
            }
        }
    }

    fn write(&self, ptr: u64, values: &[u32]) {
        // SAFETY: `values` outlives the copy: `read`/`synchronize` below.
        unsafe { result::memcpy_htod_async(ptr, values, self.stream).unwrap() }
    }

    /// The stream's result, by the caller's own synchronization.
    fn read(&self, ptr: u64) -> Vec<u32> {
        let mut out = vec![0u32; N];
        // SAFETY: `out` lives until the stream is synchronized.
        unsafe {
            result::memcpy_dtoh_async(&mut out, ptr, self.stream).unwrap();
            result::stream::synchronize(self.stream).unwrap();
        }
        out
    }

    /// Destroys the stream and frees the memory: errors if `CubeCL` had
    /// destroyed or freed any of them.
    fn release(self) {
        // SAFETY: nothing is queued on the stream any more (`read` synchronized).
        unsafe {
            result::stream::destroy(self.stream).unwrap();
            result::free_sync(self.input).unwrap();
            result::free_sync(self.output).unwrap();
        }
    }
}

#[test]
fn launches_reach_the_bound_stream_before_returning() {
    let (client, _context) = setup();
    let owned = [Owned::new(), Owned::new()];

    // SAFETY: both streams outlive the client: they are destroyed at the end of
    // this test binary's only test, after its last call.
    let ids: Vec<_> = owned
        .iter()
        .map(|o| unsafe { client.bind_stream(o.stream as u64) }.unwrap())
        .collect();
    assert_ne!(ids[0], ids[1], "two caller streams share a slot");
    assert!(ids.iter().all(|id| id.is_bound()));
    assert_eq!(
        unsafe { client.bind_stream(owned[0].stream as u64) }.unwrap(),
        ids[0],
        "binding a stream again gives the same id"
    );

    for round in 0..4u32 {
        for (k, (o, id)) in owned.iter().zip(&ids).enumerate() {
            let value = round * 10 + k as u32;
            let input: Vec<u32> = (0..N as u32).map(|i| i ^ value).collect();
            // The caller writes the input on its stream, then the kernel runs on
            // the same stream: no synchronization in between.
            o.write(o.input, &input);
            let (input_h, output_h) = id.executes(|| {
                // SAFETY: the memory lives until `release`, after the handles
                // are unregistered and the stream synchronized.
                let input_h = unsafe { client.register_external(o.input, (N * 4) as u64) }.unwrap();
                let output_h =
                    unsafe { client.register_external(o.output, (N * 4) as u64) }.unwrap();
                add_one::launch(
                    &client,
                    CubeCount::new_1d((N / 256) as u32),
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(input_h.clone(), N) },
                    unsafe { BufferArg::from_raw_parts(output_h.clone(), N) },
                );
                (input_h, output_h)
            });
            // The caller reads on its stream right away, synchronizing only it.
            // Nothing between the launch and this read waits on the server:
            // only the transport can have put the launch on the stream first.
            let out = o.read(o.output);
            let expected: Vec<u32> = input.iter().map(|v| v + 1).collect();
            assert!(
                out == expected,
                "round {round}, stream {k}: output not the kernel's"
            );
            id.executes(|| {
                client.unregister_external(input_h).unwrap();
                client.unregister_external(output_h).unwrap();
            });
            // Unregistering freed nothing: the caller's memory is still its own.
            let again = o.read(o.output);
            assert!(
                again == expected,
                "round {round}, stream {k}: memory changed after unregistering"
            );
        }
    }

    for o in owned {
        o.release();
    }
}

/// Counts what the server takes from and returns to the caller's allocator.
#[derive(Default)]
struct Counting {
    live: std::sync::Mutex<std::collections::HashMap<u64, u64>>,
    allocations: std::sync::atomic::AtomicUsize,
    frees: std::sync::atomic::AtomicUsize,
}

impl cubecl_core::server::StreamAllocator for Counting {
    fn allocate(&self, size: u64, _stream: u64) -> Option<u64> {
        // SAFETY: the server calls this with the device's context current.
        let ptr = unsafe { result::malloc_sync(size as usize) }.ok()?;
        self.live.lock().unwrap().insert(ptr, size);
        self.allocations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(ptr)
    }

    fn free(&self, ptr: u64, _stream: u64) {
        assert!(
            self.live.lock().unwrap().remove(&ptr).is_some(),
            "freed memory the allocator did not hand out, or freed it twice"
        );
        // SAFETY: `ptr` came from `allocate`; `cuMemFree` waits for work using it.
        unsafe { result::free_sync(ptr) }.unwrap();
        self.frees
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[test]
fn a_bound_streams_memory_comes_from_its_allocator() {
    use std::sync::atomic::Ordering::Relaxed;
    let (client, _context) = setup();
    let owned = Owned::new();
    let counting = std::sync::Arc::new(Counting::default());
    // SAFETY: the stream outlives the client's use of it (destroyed at the end).
    let id =
        unsafe { client.bind_stream_with(owned.stream as u64, Some(counting.clone())) }.unwrap();

    for round in 0..4u32 {
        let input: Vec<u32> = (0..N as u32).map(|i| i ^ round).collect();
        owned.write(owned.input, &input);
        let out = id.executes(|| {
            let input_h = unsafe { client.register_external(owned.input, (N * 4) as u64) }.unwrap();
            // The output is the server's own: it comes from the allocator.
            let output_h = client.empty(N * 4);
            add_one::launch(
                &client,
                CubeCount::new_1d((N / 256) as u32),
                CubeDim::new_1d(256),
                unsafe { BufferArg::from_raw_parts(input_h.clone(), N) },
                unsafe { BufferArg::from_raw_parts(output_h.clone(), N) },
            );
            let bytes = client.read_one(output_h).unwrap();
            // An external handle reads like any other: it counts as allocated,
            // and no pool claims it.
            let read_back = client.read_one(input_h.clone()).unwrap();
            assert!(read_back[..] == *bytemuck::cast_slice::<u32, u8>(&input));
            client.unregister_external(input_h).unwrap();
            bytes
        });
        let out: &[u32] = bytemuck::cast_slice(&out);
        assert!(
            out.iter().zip(&input).all(|(o, i)| *o == i + 1),
            "round {round}"
        );
    }

    let held = |client: &Client| {
        id.executes(|| client.memory_report(cubecl_core::MemoryScope::CurrentStream))
    };
    let report = held(&client);
    let pools = &report.streams[0].pools;
    assert!(
        pools.dynamic.iter().all(|pool| pool.page_count == 0) && pools.persistent.page_count == 0,
        "a bound stream with an allocator pools nothing: {pools:?}"
    );
    assert!(
        counting.allocations.load(Relaxed) >= 4,
        "the outputs came from the allocator"
    );

    id.executes(|| client.memory_cleanup()).unwrap();
    let live = counting.live.lock().unwrap().len();
    let dedicated = held(&client).streams[0].pools.dedicated.page_count;
    assert_eq!(
        live as u64, dedicated,
        "every allocation the server still holds is one the allocator handed out, and nothing else is live"
    );
    // Nothing is kept once freed: every allocation is back with the allocator.
    assert_eq!(live, 0, "dedicated allocations are returned once freed");
    assert_eq!(
        counting.frees.load(Relaxed),
        counting.allocations.load(Relaxed)
    );
    owned.release();
}

/// Device memory reserved before the capture and handed out in pieces, as
/// a framework's graph pool is: an allocation inside the capture calls no API.
struct Reserved {
    base: u64,
    next: std::sync::atomic::AtomicU64,
}

impl Reserved {
    const SIZE: u64 = 1 << 20;

    fn new() -> Self {
        // SAFETY: a context is current (`setup`).
        let base = unsafe { result::malloc_sync(Self::SIZE as usize) }.unwrap();
        Self {
            base,
            next: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl cubecl_core::server::StreamAllocator for Reserved {
    fn allocate(&self, size: u64, _stream: u64) -> Option<u64> {
        let size = size.next_multiple_of(256);
        let offset = self
            .next
            .fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        (offset + size <= Self::SIZE).then_some(self.base + offset)
    }

    fn free(&self, _ptr: u64, _stream: u64) {}
}

#[cube(launch_unchecked)]
fn shapes(input: &Tensor<f32>, out: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        out[0] = input.shape(0) as u32;
        out[1] = input.shape(1) as u32;
        out[2] = input.stride(0) as u32;
    }
}

#[test]
fn a_launch_first_seen_inside_the_callers_capture_replays() {
    // The caller captures its own stream; the server never learns of it. A
    // shape the server has not seen needs its metadata written inside the
    // capture, with no host memory: every replay must see that shape.
    use cudarc::driver::sys;
    let (client, _context) = setup();
    let owned = Owned::new();
    // A stream its owner captures needs an allocator that allocates nothing
    // through the driver inside the capture.
    let reserved = std::sync::Arc::new(Reserved::new());
    // SAFETY: the stream outlives the client's use of it (destroyed at the end).
    let id = unsafe { client.bind_stream_with(owned.stream as u64, Some(reserved)) }.unwrap();
    let (rows, cols) = (37usize, 113usize);
    let launch = || {
        id.executes(|| {
            let input =
                unsafe { client.register_external(owned.input, (rows * cols * 4) as u64) }.unwrap();
            let out = unsafe { client.register_external(owned.output, 16) }.unwrap();
            unsafe {
                shapes::launch_unchecked(
                    &client,
                    CubeCount::new_single(),
                    CubeDim::new_1d(1),
                    TensorArg::from_raw_parts(input.clone(), [cols, 1].into(), [rows, cols].into()),
                    BufferArg::from_raw_parts(out.clone(), 4),
                )
            };
            client.unregister_external(input).unwrap();
            client.unregister_external(out).unwrap();
        })
    };
    let capture = || {
        use cudarc::driver::sys;
        let (mut graph, mut exec) = (core::ptr::null_mut(), core::ptr::null_mut());
        // SAFETY: the graph and its executable are destroyed before the memory.
        unsafe {
            sys::cuStreamBeginCapture_v2(
                owned.stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .result()
            .unwrap();
            launch();
            sys::cuStreamEndCapture(owned.stream, &mut graph)
                .result()
                .expect("the capture holds: nothing in the launch broke it");
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
                .result()
                .unwrap();
        }
        (graph, exec)
    };
    let expected = [rows as u32, cols as u32, cols as u32];
    let check = |what: &str| {
        let out = owned.read(owned.output);
        assert_eq!(&out[..3], &expected, "{what}");
    };
    let replay = |exec| {
        owned.write(owned.output, &[0u32; 4]);
        unsafe { sys::cuGraphLaunch(exec, owned.stream).result().unwrap() };
    };

    let (graph, exec) = capture();
    // The shape was first seen inside the capture, whose writes have not run:
    // an eager launch of it must not find their buffer.
    owned.write(owned.output, &[0u32; 4]);
    launch();
    check("eager launch after the capture, before any replay");
    for _ in 0..2 {
        replay(exec);
        check("replay");
    }
    // A second capture of the same shape must write its own metadata, not rely
    // on the first graph's replay or on an eager buffer.
    let (graph_2, exec_2) = capture();
    replay(exec_2);
    check("replay of a second graph of the same shape");
    unsafe {
        for (graph, exec) in [(graph, exec), (graph_2, exec_2)] {
            sys::cuGraphExecDestroy(exec).result().unwrap();
            sys::cuGraphDestroy(graph).result().unwrap();
        }
    }
    owned.release();
}

/// Concurrent launches across 4 distinct bound streams on `Transport::CallingThread`
/// run through per-stream locking while interleaved with exclusive server calls
/// (`bind_stream`, `register_external`, `unregister_external`) on a 5th thread.
#[test]
fn concurrent_bound_streams_launch_prepared_and_warm_launch_with_exclusive_interleaving() {
    use std::sync::{Arc, Barrier};

    let (client, context) = setup();
    let owned: Vec<Arc<Owned>> = (0..4).map(|_| Arc::new(Owned::new())).collect();
    let ids: Vec<_> = owned
        .iter()
        .map(|o| unsafe { client.bind_stream(o.stream as u64) }.unwrap())
        .collect();

    // Prepare once and warm up once so both `launch_prepared` and warm `launch`
    // hit the concurrent per-stream path.
    let prepared = ids[0].executes(|| {
        let in_h = unsafe { client.register_external(owned[0].input, (N * 4) as u64) }.unwrap();
        let out_h = unsafe { client.register_external(owned[0].output, (N * 4) as u64) }.unwrap();
        let prep = add_one::prepare(
            &client,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(in_h.clone(), N) },
            unsafe { BufferArg::from_raw_parts(out_h.clone(), N) },
        )
        .expect("prepare succeeds");
        add_one::launch(
            &client,
            CubeCount::new_1d((N / 256) as u32),
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(in_h.clone(), N) },
            unsafe { BufferArg::from_raw_parts(out_h.clone(), N) },
        );
        client.check(&[in_h.clone(), out_h.clone()]).unwrap();
        client.unregister_external(in_h).unwrap();
        client.unregister_external(out_h).unwrap();
        prep
    });

    let barrier = Arc::new(Barrier::new(5));
    let mut workers = Vec::with_capacity(5);
    for (tid, (o, id)) in owned.iter().cloned().zip(ids.iter().copied()).enumerate() {
        let client = client.clone();
        let context = context.clone();
        let prepared = prepared.clone();
        let barrier = Arc::clone(&barrier);
        workers.push(std::thread::spawn(move || {
            context.bind_to_thread().unwrap();
            let input: Vec<u32> = (0..N as u32)
                .map(|i| i.wrapping_add(tid as u32 * 17))
                .collect();
            let expected: Vec<u32> = input.iter().map(|v| v + 1).collect();
            o.write(o.input, &input);
            let (in_h, out_h) = id.executes(|| {
                let in_h = unsafe { client.register_external(o.input, (N * 4) as u64) }.unwrap();
                let out_h = unsafe { client.register_external(o.output, (N * 4) as u64) }.unwrap();
                (in_h, out_h)
            });
            barrier.wait();
            for iter in 0..40 {
                id.executes(|| {
                    if iter % 2 == 0 {
                        unsafe {
                            add_one::launch_prepared(
                                &client,
                                &prepared,
                                CubeCount::new_1d((N / 256) as u32),
                                BufferArg::from_raw_parts(in_h.clone(), N),
                                BufferArg::from_raw_parts(out_h.clone(), N),
                            );
                        }
                    } else {
                        add_one::launch(
                            &client,
                            CubeCount::new_1d((N / 256) as u32),
                            CubeDim::new_1d(256),
                            unsafe { BufferArg::from_raw_parts(in_h.clone(), N) },
                            unsafe { BufferArg::from_raw_parts(out_h.clone(), N) },
                        );
                    }
                    client.check(&[in_h.clone(), out_h.clone()]).unwrap();
                });
            }
            let got = o.read(o.output);
            assert_eq!(got, expected, "thread {tid} stream output mismatch");
            id.executes(|| {
                client.unregister_external(in_h).unwrap();
                client.unregister_external(out_h).unwrap();
            });
        }));
    }

    // 5th thread periodically exercises exclusive write-lock paths while the 4
    // streams launch concurrently.
    {
        let client = client.clone();
        let context = context.clone();
        let barrier = Arc::clone(&barrier);
        let extra = Owned::new();
        let extra_id = unsafe { client.bind_stream(extra.stream as u64) }.unwrap();
        workers.push(std::thread::spawn(move || {
            context.bind_to_thread().unwrap();
            barrier.wait();
            for _ in 0..10 {
                assert_eq!(
                    unsafe { client.bind_stream(extra.stream as u64) }.unwrap(),
                    extra_id
                );
                extra_id.executes(|| {
                    let h =
                        unsafe { client.register_external(extra.input, (N * 4) as u64) }.unwrap();
                    client.unregister_external(h).unwrap();
                });
                std::thread::yield_now();
            }
            extra.release();
        }));
    }

    for w in workers {
        w.join().expect("worker thread panicked");
    }
    for o in owned {
        Arc::try_unwrap(o).ok().expect("unique owner").release();
    }
}

/// Multiple threads launching concurrently onto the SAME bound stream serialize
/// cleanly via that stream's per-stream mutex with zero data corruption.
#[test]
fn concurrent_same_bound_stream_serializes_cleanly() {
    use std::sync::{Arc, Barrier};

    let (client, context) = setup();
    let shared_stream = result::stream::create(result::stream::StreamKind::NonBlocking).unwrap();
    let shared_stream_raw = shared_stream as usize;
    let shared_id = unsafe { client.bind_stream(shared_stream as u64) }.unwrap();

    // Disjoint buffers per thread, all launched on `shared_stream`.
    let bufs: Vec<(u64, u64)> = (0..4)
        .map(|_| unsafe {
            (
                result::malloc_sync(N * 4).unwrap(),
                result::malloc_sync(N * 4).unwrap(),
            )
        })
        .collect();

    let prepared = shared_id.executes(|| {
        let in_h = unsafe { client.register_external(bufs[0].0, (N * 4) as u64) }.unwrap();
        let out_h = unsafe { client.register_external(bufs[0].1, (N * 4) as u64) }.unwrap();
        let prep = add_one::prepare(
            &client,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(in_h.clone(), N) },
            unsafe { BufferArg::from_raw_parts(out_h.clone(), N) },
        )
        .expect("prepare succeeds");
        client.unregister_external(in_h).unwrap();
        client.unregister_external(out_h).unwrap();
        prep
    });

    let barrier = Arc::new(Barrier::new(4));
    let mut workers = Vec::with_capacity(4);
    for (tid, &(in_ptr, out_ptr)) in bufs.iter().enumerate() {
        let client = client.clone();
        let context = context.clone();
        let prepared = prepared.clone();
        let barrier = Arc::clone(&barrier);
        workers.push(std::thread::spawn(move || {
            let shared_stream = shared_stream_raw as CUstream;
            context.bind_to_thread().unwrap();
            let input: Vec<u32> = (0..N as u32)
                .map(|i| i.wrapping_add(tid as u32 * 31))
                .collect();
            let expected: Vec<u32> = input.iter().map(|v| v + 1).collect();
            unsafe { result::memcpy_htod_async(in_ptr, &input, shared_stream).unwrap() };
            let (in_h, out_h) = shared_id.executes(|| {
                let in_h = unsafe { client.register_external(in_ptr, (N * 4) as u64) }.unwrap();
                let out_h = unsafe { client.register_external(out_ptr, (N * 4) as u64) }.unwrap();
                (in_h, out_h)
            });
            barrier.wait();
            for _ in 0..30 {
                shared_id.executes(|| {
                    unsafe {
                        add_one::launch_prepared(
                            &client,
                            &prepared,
                            CubeCount::new_1d((N / 256) as u32),
                            BufferArg::from_raw_parts(in_h.clone(), N),
                            BufferArg::from_raw_parts(out_h.clone(), N),
                        );
                    }
                    client.check(&[in_h.clone(), out_h.clone()]).unwrap();
                });
            }
            let mut got = vec![0u32; N];
            unsafe {
                result::memcpy_dtoh_async(&mut got, out_ptr, shared_stream).unwrap();
                result::stream::synchronize(shared_stream).unwrap();
            }
            assert_eq!(got, expected, "same-stream thread {tid} output mismatch");
            shared_id.executes(|| {
                client.unregister_external(in_h).unwrap();
                client.unregister_external(out_h).unwrap();
            });
        }));
    }

    for w in workers {
        w.join().expect("worker thread panicked");
    }
    unsafe {
        result::stream::destroy(shared_stream).unwrap();
        for (in_ptr, out_ptr) in bufs {
            result::free_sync(in_ptr).unwrap();
            result::free_sync(out_ptr).unwrap();
        }
    }
}

/// F03 regression: warm and prepared concurrent launches on a bound stream must
/// delegate forbidden writes to read-only imported host memory to the exclusive
/// refusal path (`IoError::HostMemoryRefused`) and leave host bytes untouched.
#[test]
fn concurrent_warm_and_prepared_launch_refuse_forbidden_host_memory_writes() {
    use cubecl_common::bytes::Bytes;
    use cubecl_server::server::{IoError, ServerError};
    use cubecl_server::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange};

    let (client, _context) = setup();
    if !client.features().host_memory_import {
        return;
    }

    let word_count = HOST_MEMORY_ALIGNMENT_BYTES / 4;
    let owned = Owned::new();
    let stream_id = unsafe { client.bind_stream(owned.stream as u64) }.unwrap();

    // Warm up and prepare `add_one` on the bound stream so both warm `launch`
    // and `launch_prepared` enter `dispatch_loaded_concurrent`.
    let (in_h, out_h, prepared) = stream_id.executes(|| {
        let in_h = unsafe { client.register_external(owned.input, (N * 4) as u64) }.unwrap();
        let out_h = unsafe { client.register_external(owned.output, (N * 4) as u64) }.unwrap();
        let prep = add_one::prepare(
            &client,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(in_h.clone(), word_count) },
            unsafe { BufferArg::from_raw_parts(out_h.clone(), word_count) },
        )
        .expect("prepare succeeds");
        unsafe {
            add_one::launch(
                &client,
                CubeCount::new_1d((word_count as u32).div_ceil(256)),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(in_h.clone(), word_count),
                BufferArg::from_raw_parts(out_h.clone(), word_count),
            );
        }
        client.check(&[in_h.clone(), out_h.clone()]).unwrap();
        (in_h, out_h, prep)
    });

    let mut host_mem =
        Bytes::zeroed_aligned(HOST_MEMORY_ALIGNMENT_BYTES, HOST_MEMORY_ALIGNMENT_BYTES).unwrap();
    for (idx, chunk) in host_mem.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *chunk = (idx as u32 ^ 0x5a5a_a5a5).to_le_bytes();
    }
    let expected_bytes = host_mem.to_vec();
    let host_arc = std::sync::Arc::new(host_mem);

    fn is_host_memory_refused(err: &ServerError) -> bool {
        match err {
            ServerError::Io(IoError::HostMemoryRefused { .. }) => true,
            ServerError::Unwritten { root, .. } => is_host_memory_refused(root),
            ServerError::Several { errors, .. } => errors.iter().any(is_host_memory_refused),
            _ => false,
        }
    }

    // 1. Warm launch writing to imported read-only host memory must be refused.
    stream_id.executes(|| {
        let range =
            HostRange::new(host_arc.clone(), 0..HOST_MEMORY_ALIGNMENT_BYTES as u64).unwrap();
        let host_handle = client.import_host_memory(range).unwrap();
        unsafe {
            add_one::launch(
                &client,
                CubeCount::new_1d((word_count as u32).div_ceil(256)),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(in_h.clone(), word_count),
                BufferArg::from_raw_parts(host_handle.clone(), word_count),
            );
        }
        let err = client
            .check([&host_handle])
            .expect_err("warm launch writing read-only host memory must be refused");
        assert!(
            is_host_memory_refused(&err),
            "expected HostMemoryRefused for warm launch, got: {err:?}"
        );
    });
    unsafe { result::stream::synchronize(owned.stream).unwrap() };
    assert_eq!(
        &host_arc[..],
        expected_bytes.as_slice(),
        "warm launch modified read-only host memory"
    );

    // 2. Prepared launch writing to imported read-only host memory must be refused.
    stream_id.executes(|| {
        let range =
            HostRange::new(host_arc.clone(), 0..HOST_MEMORY_ALIGNMENT_BYTES as u64).unwrap();
        let host_handle = client.import_host_memory(range).unwrap();
        unsafe {
            add_one::launch_prepared(
                &client,
                &prepared,
                CubeCount::new_1d((word_count as u32).div_ceil(256)),
                BufferArg::from_raw_parts(in_h.clone(), word_count),
                BufferArg::from_raw_parts(host_handle.clone(), word_count),
            );
        }
        let err = client
            .check([&host_handle])
            .expect_err("prepared launch writing read-only host memory must be refused");
        assert!(
            is_host_memory_refused(&err),
            "expected HostMemoryRefused for prepared launch, got: {err:?}"
        );
    });
    unsafe { result::stream::synchronize(owned.stream).unwrap() };
    assert_eq!(
        &host_arc[..],
        expected_bytes.as_slice(),
        "prepared launch modified read-only host memory"
    );

    stream_id.executes(|| {
        client.unregister_external(in_h).unwrap();
        client.unregister_external(out_h).unwrap();
    });
    owned.release();
}

/// F04 regression: a deterministic post-submission `cuLaunchKernel` failure on
/// the concurrent path (`CubeCount::Static(1, u32::MAX, 1)`) publishes its
/// failure before releasing stream/shared locks, so neither `check()` nor a
/// downstream consumer launch can observe an empty failure graph or overwrite
/// downstream memory, and the failed launch is never retried.
#[test]
fn concurrent_launch_failure_publishes_without_window_or_retry() {
    let (client, _context) = setup();
    let owned = Owned::new();
    let final_ptr = unsafe { result::malloc_sync(N * 4).unwrap() };
    let stream_id = unsafe { client.bind_stream(owned.stream as u64) }.unwrap();

    let (in_h, mid_h, final_h, prepared) = stream_id.executes(|| {
        let in_h = unsafe { client.register_external(owned.input, (N * 4) as u64) }.unwrap();
        let mid_h = unsafe { client.register_external(owned.output, (N * 4) as u64) }.unwrap();
        let final_h = unsafe { client.register_external(final_ptr, (N * 4) as u64) }.unwrap();
        let prep = add_one::prepare(
            &client,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(in_h.clone(), N) },
            unsafe { BufferArg::from_raw_parts(mid_h.clone(), N) },
        )
        .expect("prepare succeeds");
        // Warm up once so warm `launch` and `launch_prepared` both take the
        // concurrent per-stream path.
        unsafe {
            add_one::launch(
                &client,
                CubeCount::new_1d((N / 256) as u32),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(in_h.clone(), N),
                BufferArg::from_raw_parts(mid_h.clone(), N),
            );
        }
        client.check(&[in_h.clone(), mid_h.clone()]).unwrap();
        (in_h, mid_h, final_h, prep)
    });

    // Seed `mid` and `final` with distinct sentinel patterns.
    let mid_sentinel = vec![0x1111_2222u32; N];
    let final_sentinel = vec![0x3333_4444u32; N];
    unsafe {
        result::memcpy_htod_async(owned.output, &mid_sentinel, owned.stream).unwrap();
        result::memcpy_htod_async(final_ptr, &final_sentinel, owned.stream).unwrap();
        result::stream::synchronize(owned.stream).unwrap();
    }

    // 1. Prepared concurrent launch with invalid grid dim fails deterministically
    // in `cuLaunchKernel`, taints `mid_h`, skips consumer `mid_h -> final_h`, and
    // propagates the failure to `final_h` without touching `final_ptr`.
    stream_id.executes(|| {
        unsafe {
            add_one::launch_prepared(
                &client,
                &prepared,
                CubeCount::Static(1, u32::MAX, 1),
                BufferArg::from_raw_parts(in_h.clone(), N),
                BufferArg::from_raw_parts(mid_h.clone(), N),
            );
        }
        let mid_err = client
            .check([&mid_h])
            .expect_err("failed prepared concurrent launch must taint its output");
        assert!(
            mid_err.to_string().contains("INVALID") || mid_err.to_string().contains("launch"),
            "unexpected prepared failure error: {mid_err}"
        );
        // Consumer reading tainted `mid_h` must be skipped and propagate error to `final_h`.
        unsafe {
            add_one::launch_prepared(
                &client,
                &prepared,
                CubeCount::new_1d((N / 256) as u32),
                BufferArg::from_raw_parts(mid_h.clone(), N),
                BufferArg::from_raw_parts(final_h.clone(), N),
            );
        }
        client
            .check([&final_h])
            .expect_err("consumer of tainted concurrent output must propagate failure");
    });

    let mut got_mid = vec![0u32; N];
    let mut got_final = vec![0u32; N];
    unsafe {
        result::memcpy_dtoh_async(&mut got_mid, owned.output, owned.stream).unwrap();
        result::memcpy_dtoh_async(&mut got_final, final_ptr, owned.stream).unwrap();
        result::stream::synchronize(owned.stream).unwrap();
    }
    assert_eq!(got_mid, mid_sentinel, "failed prepared launch wrote mid");
    assert_eq!(
        got_final, final_sentinel,
        "skipped consumer overwrote final buffer"
    );

    // 2. Repair `mid_h` and `final_h` with valid launches so failure graph is empty
    // again, then inject the same deterministic failure through warm `add_one::launch`.
    stream_id.executes(|| {
        unsafe {
            add_one::launch_prepared(
                &client,
                &prepared,
                CubeCount::new_1d((N / 256) as u32),
                BufferArg::from_raw_parts(in_h.clone(), N),
                BufferArg::from_raw_parts(mid_h.clone(), N),
            );
            add_one::launch_prepared(
                &client,
                &prepared,
                CubeCount::new_1d((N / 256) as u32),
                BufferArg::from_raw_parts(mid_h.clone(), N),
                BufferArg::from_raw_parts(final_h.clone(), N),
            );
        }
        client.check(&[mid_h.clone(), final_h.clone()]).unwrap();

        unsafe {
            add_one::launch(
                &client,
                CubeCount::Static(1, u32::MAX, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(in_h.clone(), N),
                BufferArg::from_raw_parts(mid_h.clone(), N),
            );
        }
        client
            .check([&mid_h])
            .expect_err("failed warm concurrent launch must taint its output");
        // Repair before exit so subsequent tests in this binary observe a clean failure graph.
        unsafe {
            add_one::launch_prepared(
                &client,
                &prepared,
                CubeCount::new_1d((N / 256) as u32),
                BufferArg::from_raw_parts(in_h.clone(), N),
                BufferArg::from_raw_parts(mid_h.clone(), N),
            );
        }
        client.check([&mid_h]).unwrap();

        client.unregister_external(in_h).unwrap();
        client.unregister_external(mid_h).unwrap();
        client.unregister_external(final_h).unwrap();
    });
    unsafe {
        result::stream::synchronize(owned.stream).unwrap();
        result::free_sync(final_ptr).unwrap();
    }
    owned.release();
}

/// F04 two-thread regression: two competing OS threads on `Transport::CallingThread`
/// share a bound stream while Thread A injects deterministic `cuLaunchKernel`
/// failures (`CubeCount::Static(1, u32::MAX, 1)`) and Thread B races `check()`
/// and downstream consumer launches against it across repeated barriers.
///
/// Asserts:
/// 1. Monotonicity: once Thread B observes `Err` during a round, it never
///    observes `Ok(())` again before repair.
/// 2. Immediate post-return visibility: once Thread A's failing launch returns,
///    Thread B's `check()` immediately observes `Err`, and a competing consumer
///    launch (both with and without a preceding `check()`) is skipped with
///    taint propagated and downstream memory left untouched.
#[test]
fn concurrent_two_thread_launch_failure_publication_is_monotonic_and_skips_consumer() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    /// Two-party rendezvous with bounded wait and immediate peer wake-up on abort/panic,
    /// so an assertion failure on either thread never hangs the other on a barrier.
    struct AbortableRendezvous {
        state: Mutex<(usize, usize, bool)>,
        cv: Condvar,
    }

    impl AbortableRendezvous {
        fn new() -> Self {
            Self {
                state: Mutex::new((0, 0, false)),
                cv: Condvar::new(),
            }
        }

        fn abort(&self) {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.2 = true;
            self.cv.notify_all();
        }

        fn is_aborted(&self) -> bool {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).2
        }

        fn wait(&self, timeout: Duration) -> Result<(), &'static str> {
            let deadline = Instant::now() + timeout;
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.2 {
                return Err("peer aborted");
            }
            let epoch = guard.1;
            guard.0 += 1;
            if guard.0 == 2 {
                guard.0 = 0;
                guard.1 = epoch.wrapping_add(1);
                self.cv.notify_all();
                return Ok(());
            }
            loop {
                if guard.2 {
                    return Err("peer aborted");
                }
                if guard.1 != epoch {
                    return Ok(());
                }
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    guard.2 = true;
                    self.cv.notify_all();
                    return Err("rendezvous timed out");
                };
                let (next_guard, wait_res) = self
                    .cv
                    .wait_timeout(guard, rem)
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
                if wait_res.timed_out() && !guard.2 && guard.1 == epoch {
                    guard.2 = true;
                    self.cv.notify_all();
                    return Err("rendezvous timed out");
                }
            }
        }
    }

    struct AbortOnDrop {
        rendezvous: Arc<AbortableRendezvous>,
        armed: bool,
    }

    impl AbortOnDrop {
        fn new(rendezvous: Arc<AbortableRendezvous>) -> Self {
            Self {
                rendezvous,
                armed: true,
            }
        }

        fn disarm(&mut self) {
            self.armed = false;
        }
    }

    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            if self.armed {
                self.rendezvous.abort();
            }
        }
    }

    const ELEMS: usize = 4096;
    const ROUNDS: u32 = 24;
    const SYNC_TIMEOUT: Duration = Duration::from_secs(10);

    let (client, context) = setup();
    let stream = result::stream::create(result::stream::StreamKind::NonBlocking).unwrap();
    let stream_raw = stream as usize;
    let stream_id = unsafe { client.bind_stream(stream as u64) }.unwrap();

    let in_ptr = unsafe { result::malloc_sync(ELEMS * 4).unwrap() };
    let mid_ptr = unsafe { result::malloc_sync(ELEMS * 4).unwrap() };
    let final_ptr = unsafe { result::malloc_sync(ELEMS * 4).unwrap() };
    let final2_ptr = unsafe { result::malloc_sync(ELEMS * 4).unwrap() };

    let input_vals = vec![7u32; ELEMS];
    unsafe {
        result::memcpy_htod_async(in_ptr, &input_vals, stream).unwrap();
        result::stream::synchronize(stream).unwrap();
    }

    let (in_h, mid_h, final_h, final2_h, prepared) = stream_id.executes(|| {
        let in_h = unsafe { client.register_external(in_ptr, (ELEMS * 4) as u64) }.unwrap();
        let mid_h = unsafe { client.register_external(mid_ptr, (ELEMS * 4) as u64) }.unwrap();
        let final_h = unsafe { client.register_external(final_ptr, (ELEMS * 4) as u64) }.unwrap();
        let final2_h = unsafe { client.register_external(final2_ptr, (ELEMS * 4) as u64) }.unwrap();
        let prep = add_one::prepare(
            &client,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(in_h.clone(), ELEMS) },
            unsafe { BufferArg::from_raw_parts(mid_h.clone(), ELEMS) },
        )
        .expect("prepare succeeds");
        // Warm up once so subsequent launches hit `dispatch_loaded_concurrent`.
        unsafe {
            add_one::launch_prepared(
                &client,
                &prep,
                CubeCount::new_1d((ELEMS / 256) as u32),
                BufferArg::from_raw_parts(in_h.clone(), ELEMS),
                BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
            );
        }
        client.check(&[in_h.clone(), mid_h.clone()]).unwrap();
        (in_h, mid_h, final_h, final2_h, prep)
    });

    let rendezvous = Arc::new(AbortableRendezvous::new());
    let launch_returned = Arc::new(AtomicBool::new(false));

    let observer = {
        let client = client.clone();
        let context = context.clone();
        let prepared = prepared.clone();
        let mid_h = mid_h.clone();
        let final_h = final_h.clone();
        let final2_h = final2_h.clone();
        let rendezvous = Arc::clone(&rendezvous);
        let launch_returned = Arc::clone(&launch_returned);

        std::thread::spawn(move || -> Result<(), String> {
            let mut abort_guard = AbortOnDrop::new(Arc::clone(&rendezvous));
            context
                .bind_to_thread()
                .map_err(|e| format!("observer bind_to_thread failed: {e:?}"))?;

            for round in 0..ROUNDS {
                if let Err(reason) = rendezvous.wait(SYNC_TIMEOUT) {
                    if reason == "peer aborted" {
                        abort_guard.disarm();
                        return Ok(());
                    }
                    return Err(format!(
                        "round {round}: observer start wait failed: {reason}"
                    ));
                }

                if round % 2 == 0 {
                    // Even rounds: continuously race `check([&mid_h])` against Thread A's
                    // failing concurrent launch, asserting strict monotonicity and immediate
                    // post-return error visibility, then launch a consumer and verify skip.
                    let deadline = Instant::now() + SYNC_TIMEOUT;
                    let mut saw_err = false;
                    while !launch_returned.load(Ordering::Acquire) {
                        if rendezvous.is_aborted() {
                            abort_guard.disarm();
                            return Ok(());
                        }
                        if Instant::now() >= deadline {
                            return Err(format!(
                                "round {round}: timed out waiting for producer launch_returned"
                            ));
                        }
                        let res = stream_id.executes(|| client.check([&mid_h]));
                        match res {
                            Ok(()) => {
                                if saw_err {
                                    return Err(format!(
                                        "round {round}: check() regressed from Err back to Ok during concurrent failure race"
                                    ));
                                }
                            }
                            Err(_) => {
                                saw_err = true;
                            }
                        }
                    }
                    stream_id.executes(|| -> Result<(), String> {
                        if client.check([&mid_h]).is_ok() {
                            return Err(format!(
                                "round {round}: post-return check() must immediately observe failure"
                            ));
                        }
                        unsafe {
                            add_one::launch_prepared(
                                &client,
                                &prepared,
                                CubeCount::new_1d((ELEMS / 256) as u32),
                                BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                                BufferArg::from_raw_parts(final_h.clone(), ELEMS),
                            );
                        }
                        if client.check([&final_h]).is_ok() {
                            return Err(format!(
                                "round {round}: consumer launch after failed producer must propagate failure"
                            ));
                        }
                        Ok(())
                    })?;
                } else {
                    // Odd rounds: race a competing consumer launch (`mid_h -> final2_h`)
                    // directly against Thread A's failing launch (overlapping the exact
                    // read-drop -> write-drain window). Linearizability requires either:
                    // - Consumer serialized strictly before failure: `check(&final2_h)` is
                    //   `Ok` and `final2_ptr` contains `mid + 1` (9), OR
                    // - Consumer serialized strictly after failure: `check(&final2_h)` is
                    //   `Err` and `final2_ptr` still holds the untouched sentinel.
                    stream_id.executes(|| unsafe {
                        add_one::launch_prepared(
                            &client,
                            &prepared,
                            CubeCount::new_1d((ELEMS / 256) as u32),
                            BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                            BufferArg::from_raw_parts(final2_h.clone(), ELEMS),
                        );
                    });
                    // Wait until Thread A's failing launch returns, then launch a second
                    // consumer (`mid_h -> final_h`) directly without any intervening `check`
                    // on `mid_h`, which must unconditionally skip and propagate failure.
                    let deadline = Instant::now() + SYNC_TIMEOUT;
                    while !launch_returned.load(Ordering::Acquire) {
                        if rendezvous.is_aborted() {
                            abort_guard.disarm();
                            return Ok(());
                        }
                        if Instant::now() >= deadline {
                            return Err(format!(
                                "round {round}: timed out waiting for producer launch_returned"
                            ));
                        }
                        std::hint::spin_loop();
                    }
                    stream_id.executes(|| -> Result<(), String> {
                        unsafe {
                            add_one::launch_prepared(
                                &client,
                                &prepared,
                                CubeCount::new_1d((ELEMS / 256) as u32),
                                BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                                BufferArg::from_raw_parts(final_h.clone(), ELEMS),
                            );
                        }
                        if client.check([&final_h]).is_ok() {
                            return Err(format!(
                                "round {round}: post-failure direct consumer launch must propagate failure"
                            ));
                        }
                        Ok(())
                    })?;
                }

                if let Err(reason) = rendezvous.wait(SYNC_TIMEOUT) {
                    if reason == "peer aborted" {
                        abort_guard.disarm();
                        return Ok(());
                    }
                    return Err(format!(
                        "round {round}: observer round-done wait failed: {reason}"
                    ));
                }
            }
            abort_guard.disarm();
            Ok(())
        })
    };

    let expected_consumer_vals = vec![9u32; ELEMS]; // in=7 -> mid=8 -> final2=9
    let mut main_error: Option<String> = None;
    {
        let mut main_abort = AbortOnDrop::new(Arc::clone(&rendezvous));

        for round in 0..ROUNDS {
            let sentinel = 0xA000_0000u32 + round;
            let sentinel_buf = vec![sentinel; ELEMS];
            unsafe {
                result::memcpy_htod_async(final_ptr, &sentinel_buf, stream).unwrap();
                result::memcpy_htod_async(final2_ptr, &sentinel_buf, stream).unwrap();
                result::stream::synchronize(stream).unwrap();
            }
            launch_returned.store(false, Ordering::Release);

            if let Err(reason) = rendezvous.wait(SYNC_TIMEOUT) {
                if reason != "peer aborted" {
                    main_error = Some(format!(
                        "round {round}: producer start wait failed: {reason}"
                    ));
                }
                break;
            }
            stream_id.executes(|| unsafe {
                add_one::launch_prepared(
                    &client,
                    &prepared,
                    CubeCount::Static(1, u32::MAX, 1),
                    BufferArg::from_raw_parts(in_h.clone(), ELEMS),
                    BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                );
            });
            launch_returned.store(true, Ordering::Release);
            if let Err(reason) = rendezvous.wait(SYNC_TIMEOUT) {
                if reason != "peer aborted" {
                    main_error = Some(format!(
                        "round {round}: producer round-done wait failed: {reason}"
                    ));
                }
                break;
            }

            let mut got_final = vec![0u32; ELEMS];
            unsafe {
                result::memcpy_dtoh_async(&mut got_final, final_ptr, stream).unwrap();
                result::stream::synchronize(stream).unwrap();
            }
            if got_final != sentinel_buf {
                main_error = Some(format!(
                    "round {round}: skipped post-failure consumer overwrote final_ptr"
                ));
                break;
            }

            if round % 2 == 1 {
                let final2_check = stream_id.executes(|| client.check([&final2_h]));
                let mut got_final2 = vec![0u32; ELEMS];
                unsafe {
                    result::memcpy_dtoh_async(&mut got_final2, final2_ptr, stream).unwrap();
                    result::stream::synchronize(stream).unwrap();
                }
                match final2_check {
                    Ok(()) if got_final2 != expected_consumer_vals => {
                        main_error = Some(format!(
                            "round {round}: competing consumer reported Ok but did not produce clean pre-failure output"
                        ));
                        break;
                    }
                    Err(_) if got_final2 != sentinel_buf => {
                        main_error = Some(format!(
                            "round {round}: competing consumer reported Err but still overwrote final2_ptr"
                        ));
                        break;
                    }
                    _ => {}
                }
            }

            // Repair `mid_h`, `final_h`, and `final2_h` before the next round so each
            // round begins with an empty failure graph and takes the concurrent path.
            stream_id.executes(|| {
                unsafe {
                    add_one::launch_prepared(
                        &client,
                        &prepared,
                        CubeCount::new_1d((ELEMS / 256) as u32),
                        BufferArg::from_raw_parts(in_h.clone(), ELEMS),
                        BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                    );
                    add_one::launch_prepared(
                        &client,
                        &prepared,
                        CubeCount::new_1d((ELEMS / 256) as u32),
                        BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                        BufferArg::from_raw_parts(final_h.clone(), ELEMS),
                    );
                    add_one::launch_prepared(
                        &client,
                        &prepared,
                        CubeCount::new_1d((ELEMS / 256) as u32),
                        BufferArg::from_raw_parts(mid_h.clone(), ELEMS),
                        BufferArg::from_raw_parts(final2_h.clone(), ELEMS),
                    );
                }
                client
                    .check(&[mid_h.clone(), final_h.clone(), final2_h.clone()])
                    .unwrap();
            });
        }

        if main_error.is_none() {
            main_abort.disarm();
        }
    }

    let observer_res = observer.join();
    stream_id.executes(|| {
        let _ = client.unregister_external(in_h);
        let _ = client.unregister_external(mid_h);
        let _ = client.unregister_external(final_h);
        let _ = client.unregister_external(final2_h);
    });
    unsafe {
        let stream = stream_raw as CUstream;
        let _ = result::stream::synchronize(stream);
        let _ = result::stream::destroy(stream);
        let _ = result::free_sync(in_ptr);
        let _ = result::free_sync(mid_ptr);
        let _ = result::free_sync(final_ptr);
        let _ = result::free_sync(final2_ptr);
    }

    match observer_res {
        Err(payload) => std::panic::resume_unwind(payload),
        Ok(Err(observer_err)) => {
            if let Some(main_err) = main_error {
                panic!("observer failed ({observer_err}); producer also failed ({main_err})");
            }
            panic!("{observer_err}");
        }
        Ok(Ok(())) => {
            if let Some(main_err) = main_error {
                panic!("{main_err}");
            }
        }
    }
}
