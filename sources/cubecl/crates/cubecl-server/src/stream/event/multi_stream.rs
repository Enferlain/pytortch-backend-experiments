use super::{
    Aligner, EventStream, EventStreamCreator, EventStreamInner, EventStreamSyncer,
    GarbageCollector, ResolvedStreams,
};
use crate::logging::ServerLogger;
use crate::memory_management::ManagedMemoryBinding;
use crate::server::{BufferBinding, ServerError};
use crate::stream::{PoolTainter, StreamPool, TainterLender};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};
use cubecl_environment::stream::StreamId;
use cubecl_environment::sync::{Mutex, MutexGuard};
use std::sync::Arc;

/// A failure produced on a concurrent per-stream launch path, staged atomically
/// while the failing thread still holds its target stream mutex and shared
/// device read lock, and drained into [`PoolTainter`] before any subsequent
/// exclusive operation runs.
#[derive(Debug)]
struct PendingConcurrentFailure {
    written: Vec<BufferBinding>,
    error: ServerError,
}

#[derive(Debug, Default)]
struct PendingConcurrentFailures {
    count: AtomicUsize,
    queue: Mutex<Vec<PendingConcurrentFailure>>,
}

impl PendingConcurrentFailures {
    #[inline]
    fn is_empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }

    fn push(&self, written: Vec<BufferBinding>, error: ServerError) {
        let mut queue = self.queue.lock();
        queue.push(PendingConcurrentFailure { written, error });
        self.count.fetch_add(1, Ordering::Release);
    }

    fn take_all(&mut self) -> Vec<PendingConcurrentFailure> {
        let items = core::mem::take(self.queue.get_mut());
        self.count.store(0, Ordering::Release);
        items
    }
}

/// A device's streams, each ordered after the work of the others through the backend's events,
/// and the failures their memory carries.
///
/// Logical streams fold onto a pool of backend streams, `id % max_stream_count`, created on
/// first use. Resolving a stream for a task orders it after the other streams' work that the
/// task's bindings need.
///
/// # Assumptions
///
/// - `max_stream_count` is nonzero.
/// - Every write to a buffer is enqueued on its owner no later than the resolution its bind
///   cursor names.
/// - Every allocated binding handed to tainting methods was bound by a stream of this pool, or
///   its slot was never created.
///
/// # Guarantees
///
/// - Work resolved with a binding of another stream runs after the work of that stream which
///   the binding's cursor names.
/// - The memory of another stream a task binds stays allocated until the task's work is done.
/// - Slice lookups and taints on an unshared allocated binding whose slot was never created are
///   skipped, and shared peer memory carries settled failures in its write failure record.
///
/// Not guaranteed: work on the owner of a buffer is not ordered after a write into that buffer
/// by another stream (read after a foreign write), nor is a write ordered after another
/// stream's earlier read (write after read). While a stream records, its alignment flushes and
/// waits on other streams' events like any other.
#[derive(Debug)]
pub struct MultiStream<B: EventStreamSyncer> {
    /// Declared first, so it drops first: its thread is joined while the streams whose events
    /// it waits on, and whose pinned memory it releases, still exist.
    gc: GarbageCollector<B>,
    tainter: PoolTainter<EventStreamCreator<B>>,
    aligner: Aligner<B>,
    /// Failures published by concurrent per-stream launches before releasing
    /// their stream and shared device locks, drained on every exclusive entry.
    pending_concurrent: PendingConcurrentFailures,
}

impl<B: EventStreamSyncer> MultiStream<B> {
    /// A multi-stream of `max_stream_count` of `backend`'s streams.
    ///
    /// # Panics
    ///
    /// When `max_stream_count` is zero, against the Assumption that it is nonzero.
    pub fn new(logger: Arc<ServerLogger>, backend: B, max_stream_count: u8) -> Self {
        let pool = StreamPool::new(EventStreamCreator::new(backend), max_stream_count);
        Self {
            gc: GarbageCollector::new(),
            tainter: PoolTainter::new(pool, logger),
            aligner: Aligner::new(),
            pending_concurrent: PendingConcurrentFailures::default(),
        }
    }

    /// The underlying stream syncer/factory, mutably.
    pub fn backend_mut(&mut self) -> &mut B {
        self.tainter.pool_mut().factory_mut().backend_mut()
    }

    /// Gives `stream`, built around a stream the caller owns, a slot of its own
    /// (see [`StreamPool::bind`]), and returns the id that reaches it.
    pub fn bind(&mut self, stream: B::Stream) -> StreamId {
        self.drain_pending_concurrent_failures();
        self.tainter.pool_mut().bind(EventStream::new(stream))
    }

    /// The server's logger.
    pub fn logger(&self) -> &Arc<ServerLogger> {
        self.tainter.parts().logger
    }

    /// One id per created stream, each of which folds back onto its stream.
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.tainter.parts().pool.stream_ids()
    }

    /// The backend stream on `stream_id`'s slot, when it was created. Never creates one: on
    /// CUDA and HIP a stream binds to whichever context is current.
    pub fn get_mut(&mut self, stream_id: &StreamId) -> Option<&mut B::Stream> {
        self.drain_pending_concurrent_failures();
        Some(self.tainter.pool_mut().get_mut(stream_id)?.stream_mut())
    }

    /// Whether the device's failure graph is currently empty and no concurrent
    /// per-stream failures are waiting to be drained.
    #[inline]
    pub fn has_no_failures(&self) -> bool {
        self.tainter.parts().graph.is_empty() && self.pending_concurrent.is_empty()
    }

    /// Publishes a failure encountered on the concurrent per-stream launch path
    /// while the caller still holds the target stream mutex and shared device
    /// read lock. Any subsequent concurrent operation sees
    /// [`has_no_failures`](Self::has_no_failures) == `false` and falls back to
    /// exclusive access, which drains this failure into the failure graph
    /// before executing.
    pub fn record_concurrent_failure(&self, written: Vec<BufferBinding>, error: ServerError) {
        self.pending_concurrent.push(written, error);
    }

    /// Applies any failures published on the concurrent per-stream path into
    /// the device failure graph. Zero-cost on the common path when empty.
    #[inline]
    pub fn drain_pending_concurrent_failures(&mut self) {
        if !self.pending_concurrent.is_empty() {
            self.drain_pending_concurrent_failures_slow();
        }
    }

    #[cold]
    fn drain_pending_concurrent_failures_slow(&mut self) {
        for failure in self.pending_concurrent.take_all() {
            self.tainter.taint(failure.error, failure.written.iter());
        }
    }

    /// Locks the stream on `stream_id`'s slot for concurrent per-stream access under a shared
    /// server read lock. Returns `None` if the stream has not been created or bound yet.
    pub fn lock_stream(&self, stream_id: &StreamId) -> Option<MutexGuard<'_, EventStreamInner<B>>> {
        Some(self.tainter.parts().pool.get(stream_id)?.lock())
    }

    /// The streams, with `stream_id`'s ordered after the other streams' work its `handles` need.
    ///
    /// # Errors
    ///
    /// When a stream has to be created and cannot be, e.g. on a poisoned device; or when a wait
    /// cannot be honoured, because the work its event marks failed.
    pub fn resolve<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<ResolvedStreams<'_, B>, ServerError> {
        self.drain_pending_concurrent_failures();
        let (pinned, cursor) = self.aligner.align(&mut self.tainter, stream_id, handles)?;
        Ok(ResolvedStreams::new(
            &mut self.tainter,
            &mut self.gc,
            stream_id,
            cursor,
            pinned,
        ))
    }

    /// Fails when the bytes `handles` name carry a failure: a read of them would hand back
    /// whatever was in memory before the work that failed to write them.
    ///
    /// # Errors
    ///
    /// [`ServerError::Several`] naming every failure the buffers carry, each once however many
    /// buffers carry it, and every buffer that was never allocated.
    pub fn ensure_written<'a>(
        &mut self,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<(), ServerError> {
        self.drain_pending_concurrent_failures();
        self.tainter.ensure_written(handles)
    }

    /// Taint the bytes every binding in `written` names with `error`: the work that was going
    /// to write them did not run.
    pub fn taint<'a>(
        &mut self,
        error: ServerError,
        written: impl Iterator<Item = &'a BufferBinding>,
    ) {
        self.drain_pending_concurrent_failures();
        self.tainter.taint(error, written);
    }

    /// Release every failure on the bytes the bindings in `written` name: work that writes them
    /// has been enqueued.
    pub fn written<'a>(&mut self, written: impl Iterator<Item = &'a BufferBinding>) {
        self.drain_pending_concurrent_failures();
        self.tainter.written(written);
    }

    /// Record `error` as the reason `memory` was never allocated, so a read of it reports that
    /// error.
    pub fn fail_unallocated(&mut self, memory: &ManagedMemoryBinding, error: ServerError) {
        self.drain_pending_concurrent_failures();
        self.tainter.fail_unallocated(memory, error);
    }
}

impl<B: EventStreamSyncer> TainterLender for MultiStream<B> {
    type Creator = EventStreamCreator<B>;

    fn lend_tainter(&mut self) -> &mut PoolTainter<Self::Creator> {
        self.drain_pending_concurrent_failures();
        &mut self.tainter
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_backend::{GatedStreamSyncer, MAX_STREAM_COUNT};
    use super::*;
    use crate::memory_management::ManagedMemoryHandle;
    use crate::server::Handle;
    use crate::stream::test_harness::service;
    use core::sync::atomic::{AtomicBool, Ordering};

    const PRODUCER: StreamId = StreamId { value: 1 };
    const CONSUMER: StreamId = StreamId { value: 2 };

    fn multi_stream(gate: &Arc<AtomicBool>) -> MultiStream<GatedStreamSyncer> {
        let backend = GatedStreamSyncer::new(gate.clone());
        let mut streams = MultiStream::new(Arc::default(), backend, MAX_STREAM_COUNT);
        streams.resolve(PRODUCER, [].into_iter()).unwrap();
        streams.resolve(CONSUMER, [].into_iter()).unwrap();
        streams
    }

    fn wait_until_free(observer: &ManagedMemoryHandle) {
        let start = std::time::Instant::now();
        while !observer.is_free() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "pinned binding was never released"
            );
            std::thread::yield_now();
        }
    }

    #[test_log::test]
    fn a_foreign_binding_stays_pinned_until_the_release_event() {
        let gate = Arc::new(AtomicBool::new(false));
        let mut streams = multi_stream(&gate);
        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();

        drop(streams.resolve(CONSUMER, [&binding].into_iter()).unwrap());
        drop(binding);

        assert!(
            !observer.is_free(),
            "a foreign binding should stay pinned while the consumer's event is pending"
        );
        gate.store(true, Ordering::Release);
        wait_until_free(&observer);
    }

    #[test_log::test]
    fn an_already_synced_foreign_binding_is_still_pinned() {
        let gate = Arc::new(AtomicBool::new(true));
        let mut streams = multi_stream(&gate);
        let first = Handle::new(service(), PRODUCER, 10).binding();
        drop(streams.resolve(CONSUMER, [&first].into_iter()).unwrap());
        drop(first);
        gate.store(false, Ordering::Release);

        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();
        let _pinned = streams.aligner.update_shared_bindings(
            &mut streams.tainter,
            CONSUMER,
            [&binding].into_iter(),
        );
        assert!(
            streams.aligner.origins().is_empty(),
            "the consumer already synced"
        );
        drop(_pinned);
        drop(streams.resolve(CONSUMER, [&binding].into_iter()).unwrap());
        drop(binding);

        assert!(
            !observer.is_free(),
            "an already-synced foreign binding should still be pinned"
        );
        gate.store(true, Ordering::Release);
        wait_until_free(&observer);
    }

    #[test_log::test]
    fn a_recording_stream_hands_a_foreign_binding_to_its_capture() {
        let gate = Arc::new(AtomicBool::new(true));
        let mut streams = multi_stream(&gate);
        let capture = &mut streams.get_mut(&CONSUMER).unwrap().capturing;
        capture.prepare(CONSUMER).unwrap();
        capture.begin(CONSUMER).unwrap();

        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();
        drop(streams.resolve(CONSUMER, [&binding].into_iter()).unwrap());
        drop(binding);

        let capture = &mut streams.get_mut(&CONSUMER).unwrap().capturing;
        capture.end(CONSUMER).unwrap();
        let mut retained = crate::memory_management::SharedMemoryBindings::default();
        capture.move_retained_shared(&mut retained);
        assert!(!retained.is_empty(), "the capture holds the binding");
        drop(retained);
        assert!(observer.is_free(), "the collector held nothing of it");
    }

    #[cfg(feature = "storage-bytes")]
    #[test_log::test]
    fn pending_concurrent_failure_blocks_fast_path_and_drains_before_exclusive_ops() {
        use crate::memory_management::{
            ErrorGraph, FailureId, MemoryConfiguration, MemoryManagement, MemoryManagementOptions,
            PageUpdate,
        };
        use crate::storage::BytesStorage;
        use crate::stream::{StreamCapture, Tainter};
        use alloc::string::ToString;
        use alloc::vec;
        use cubecl_environment::backtrace::BackTrace;
        use cubecl_ir::MemoryDeviceProperties;
        use cubecl_runtime::server::DeviceCaptures;

        #[derive(Debug)]
        struct TaintingStream {
            memory: MemoryManagement<BytesStorage>,
            capturing: StreamCapture,
        }

        impl Tainter for TaintingStream {
            fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
                self.memory.failure(&binding.memory, binding.range())
            }
            fn taint(
                &mut self,
                binding: &BufferBinding,
                failure: FailureId,
                failures: &mut ErrorGraph,
            ) {
                self.memory
                    .taint(&binding.memory, binding.range(), failure, failures);
            }
            fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
                self.memory
                    .written(&binding.memory, binding.range(), failures);
            }
        }

        struct TaintingSyncer {
            captures: DeviceCaptures,
            logger: Arc<ServerLogger>,
        }

        impl EventStreamSyncer for TaintingSyncer {
            type Stream = TaintingStream;
            type Event = ();
            fn create_stream(&self) -> Result<Self::Stream, ServerError> {
                let properties = MemoryDeviceProperties::new(1024, 16);
                let memory = MemoryManagement::from_configuration(
                    BytesStorage::default(),
                    &properties,
                    MemoryConfiguration::ExclusivePages,
                    self.logger.clone(),
                    MemoryManagementOptions::new("tainting"),
                );
                Ok(TaintingStream {
                    memory,
                    capturing: StreamCapture::new(&self.captures),
                })
            }
            fn flush(_stream: &mut Self::Stream) -> Self::Event {}
            fn sync_device(
                _stream: &mut Self::Stream,
                _event: Self::Event,
            ) -> Result<(), ServerError> {
                Ok(())
            }
            fn sync_host(_event: Self::Event) -> Result<(), ServerError> {
                Ok(())
            }
            fn capturing_mut(stream: &mut Self::Stream) -> &mut StreamCapture {
                &mut stream.capturing
            }
            fn handle_cursor(_stream: &Self::Stream, _handle: &BufferBinding) -> u64 {
                0
            }
        }

        let logger = Arc::new(ServerLogger::default());
        let mut streams = MultiStream::new(
            logger.clone(),
            TaintingSyncer {
                captures: DeviceCaptures::default(),
                logger,
            },
            MAX_STREAM_COUNT,
        );
        streams.resolve(PRODUCER, [].into_iter()).unwrap();

        let alloc = |streams: &mut MultiStream<TaintingSyncer>| {
            let handle = Handle::new(service(), PRODUCER, 16);
            let mut failures = ErrorGraph::default();
            let memory = &mut streams.get_mut(&PRODUCER).unwrap().memory;
            let reserved = memory
                .reserve(16, PageUpdate::Allow, &mut failures)
                .unwrap();
            memory.bind(reserved, handle.memory.clone(), 0, &mut failures);
            (handle.clone().binding(), handle)
        };

        let (binding, _keep1) = alloc(&mut streams);
        assert!(streams.has_no_failures());

        // Publish a concurrent failure WITHOUT calling `drain_pending_concurrent_failures()`,
        // simulating another thread observing state between read-lock drop and write-lock drain.
        let err = ServerError::Generic {
            reason: "injected concurrent launch failure".into(),
            backtrace: BackTrace::capture(),
        };
        streams.record_concurrent_failure(vec![binding.clone()], err.clone());
        assert!(
            !streams.has_no_failures(),
            "pending concurrent failure must immediately close the concurrent fast path"
        );

        // An exclusive `ensure_written` arriving before the failing thread's drain must
        // drain and surface the exact failure instead of observing an empty failure graph.
        let got = streams
            .ensure_written([&binding].into_iter())
            .expect_err("ensure_written must observe pending concurrent failure");
        assert!(
            got.to_string()
                .contains("injected concurrent launch failure"),
            "unexpected error: {got}"
        );

        // Clear the first failure via `written`, then verify `lend_tainter()` / `read_failure()`
        // also drains pending concurrent failures before checking inputs.
        streams.written([&binding].into_iter());
        assert!(streams.has_no_failures());

        let (binding2, _keep2) = alloc(&mut streams);
        streams.record_concurrent_failure(vec![binding2.clone()], err.clone());
        assert!(!streams.has_no_failures());
        let found = streams
            .lend_tainter()
            .read_failure([&binding2].into_iter())
            .expect("lend_tainter() must drain pending concurrent failures before read_failure()");
        assert!(
            found
                .error
                .to_string()
                .contains("injected concurrent launch failure"),
            "unexpected read_failure error: {}",
            found.error
        );
        streams.written([&binding2].into_iter());
        assert!(streams.has_no_failures());

        // Verify an exclusive `written()` arriving before the failing thread's drain
        // drains the earlier failure FIRST and then cleanly repairs the buffer.
        streams.record_concurrent_failure(vec![binding2.clone()], err);
        streams.written([&binding2].into_iter());
        streams.drain_pending_concurrent_failures();
        assert!(streams.has_no_failures());
        streams.ensure_written([&binding2].into_iter()).unwrap();
    }
}
