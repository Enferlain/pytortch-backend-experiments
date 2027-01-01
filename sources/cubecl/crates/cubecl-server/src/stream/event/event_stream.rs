use super::EventStreamSyncer;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::BufferBinding;
use crate::stream::Tainter;
use cubecl_environment::collections::HashMap;
use cubecl_environment::sync::{Mutex, MutexGuard};

/// The stream state and ordering counters guarded by an [`EventStream`]'s per-stream mutex.
pub struct EventStreamInner<B: EventStreamSyncer> {
    /// The underlying backend stream.
    pub stream: B::Stream,
    /// The count of resolutions of this stream: the progress a binding's cursor is compared
    /// with.
    cursor: u64,
    /// The cursor of each other slot this stream last waited on. Keyed usage, by slot.
    last_synced: HashMap<usize, u64>,
}

impl<B: EventStreamSyncer> EventStreamInner<B> {
    /// The backend stream.
    pub fn stream(&self) -> &B::Stream {
        &self.stream
    }

    /// The backend stream, mutably.
    pub fn stream_mut(&mut self) -> &mut B::Stream {
        &mut self.stream
    }

    /// How many times this stream was resolved.
    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    /// Count one more resolution, and answer the new cursor.
    pub fn advance(&mut self) -> u64 {
        self.cursor += 1;
        self.cursor
    }

    /// The cursor of `slot` this stream last waited on, if it ever did.
    pub fn last_synced_slot(&self, slot: usize) -> Option<u64> {
        self.last_synced.get(&slot).copied()
    }

    /// Note that this stream waits on `slot`'s work up to `cursor`.
    pub fn synced(&mut self, slot: usize, cursor: u64) {
        self.last_synced.insert(slot, cursor);
    }
}

/// A backend stream with the order the multi-stream keeps beside it: how far its own work went,
/// and how far into each other slot's work it has waited.
///
/// Wrapped in a per-stream [`Mutex`] so concurrent shared-server operations on distinct streams
/// serialize only on their own stream while exclusive `&mut self` server calls bypass locking
/// via [`Mutex::get_mut`].
pub struct EventStream<B: EventStreamSyncer> {
    inner: Mutex<EventStreamInner<B>>,
}

impl<B: EventStreamSyncer> EventStream<B> {
    /// `stream`, resolved never and waiting on nothing yet.
    pub fn new(stream: B::Stream) -> Self {
        Self {
            inner: Mutex::new(EventStreamInner {
                stream,
                cursor: 0,
                last_synced: HashMap::default(),
            }),
        }
    }

    /// Locks this stream exclusively for concurrent shared-server access.
    pub fn lock(&self) -> MutexGuard<'_, EventStreamInner<B>> {
        self.inner.lock()
    }

    /// The backend stream, mutably (zero-cost under exclusive `&mut self`).
    pub fn stream_mut(&mut self) -> &mut B::Stream {
        &mut self.inner.get_mut().stream
    }

    /// How many times this stream was resolved.
    pub fn cursor(&self) -> u64 {
        self.inner.lock().cursor
    }

    /// How many times this stream was resolved (zero-cost under exclusive `&mut self`).
    pub fn cursor_mut(&mut self) -> u64 {
        self.inner.get_mut().cursor
    }

    /// Count one more resolution, and answer the new cursor.
    pub fn advance(&mut self) -> u64 {
        self.inner.get_mut().advance()
    }

    /// The cursor of `slot` this stream last waited on, if it ever did.
    pub fn last_synced_slot(&self, slot: usize) -> Option<u64> {
        self.inner.lock().last_synced_slot(slot)
    }

    /// The cursor of `slot` this stream last waited on (zero-cost under exclusive `&mut self`).
    pub fn last_synced_slot_mut(&mut self, slot: usize) -> Option<u64> {
        self.inner.get_mut().last_synced_slot(slot)
    }

    /// Note that this stream waits on `slot`'s work up to `cursor`.
    pub fn synced(&mut self, slot: usize, cursor: u64) {
        self.inner.get_mut().synced(slot, cursor);
    }
}

impl<B: EventStreamSyncer> Tainter for EventStream<B> {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.inner.lock().stream.failure(binding)
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.inner
            .get_mut()
            .stream
            .taint(binding, failure, failures)
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.inner.get_mut().stream.written(binding, failures)
    }
}

impl<B: EventStreamSyncer> core::fmt::Debug for EventStream<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let inner = self.inner.lock();
        f.debug_struct("EventStream")
            .field("stream", &inner.stream)
            .field("cursor", &inner.cursor)
            .field("last_synced", &inner.last_synced)
            .finish()
    }
}
