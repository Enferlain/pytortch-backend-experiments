use alloc::boxed::Box;
use core::any::{Any, TypeId};
use core::cell::{Cell, UnsafeCell};
use core::marker::PhantomData;
use core::sync::atomic::{AtomicUsize, Ordering};
use hashbrown::HashMap;
use parking_lot::RawRwLock;
use parking_lot::lock_api::RawRwLock as _;
use std::sync::Arc;

use crate::device::handle::{
    DeviceHandleSpec, ServerUtilitiesHandle, ServiceCreationError, SpawnedCall,
};
use crate::device::{DeviceId, DeviceService};

/// Unique non-zero thread identifier for reentrant exclusive lock tracking.
fn current_thread_tag() -> usize {
    static NEXT_TID: AtomicUsize = AtomicUsize::new(1);
    std::thread_local! {
        static TID: usize = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    }
    TID.with(|&tid| tid)
}

/// Reentrant exclusive / concurrent shared read-write lock over `T`.
///
/// - Multiple threads may hold shared read guards concurrently when no thread
///   holds an exclusive write guard.
/// - One thread may acquire the exclusive write guard reentrantly (supporting
///   nested calls to distinct services on the same device or `exclusive()`).
/// - `try_read()` returns `None` if the calling thread already holds the
///   exclusive write guard, preventing read-after-write deadlock and `&T`/`&mut T`
///   aliasing; callers fall back to the exclusive reentrant path.
struct ReentrantRwLock<T> {
    raw: RawRwLock,
    /// `0` when unlocked or shared-locked; non-zero thread tag of the owning
    /// exclusive writer while exclusively locked.
    writer_owner: AtomicUsize,
    /// Reentrant nesting depth of the exclusive writer. Only read/written by
    /// the thread currently holding the exclusive lock.
    writer_depth: Cell<usize>,
    data: UnsafeCell<T>,
}

// SAFETY: `ReentrantRwLock` provides exclusive access for `&mut` operations and
// synchronized shared access for `try_read` (which callers of `try_submit_shared`
// must ensure only touches concurrently sound fields).
unsafe impl<T: Send> Send for ReentrantRwLock<T> {}
unsafe impl<T: Send> Sync for ReentrantRwLock<T> {}

struct ReentrantWriteGuard<'a, T> {
    lock: &'a ReentrantRwLock<T>,
    /// Thread-affine: `Drop` mutates `writer_depth: Cell<usize>` and must
    /// release the exclusive lock on the thread that acquired it.
    _not_send: PhantomData<*const ()>,
}

impl<T> Drop for ReentrantWriteGuard<'_, T> {
    fn drop(&mut self) {
        let depth = self.lock.writer_depth.get();
        debug_assert!(depth > 0);
        if depth == 1 {
            self.lock.writer_depth.set(0);
            self.lock.writer_owner.store(0, Ordering::Relaxed);
            // SAFETY: this thread acquired the exclusive lock at depth 1 and
            // is releasing the outermost guard.
            unsafe { self.lock.raw.unlock_exclusive() };
        } else {
            self.lock.writer_depth.set(depth - 1);
        }
    }
}

struct ReentrantReadGuard<'a, T> {
    lock: &'a ReentrantRwLock<T>,
    /// Thread-affine: shared lock must be released on the acquiring thread.
    _not_send: PhantomData<*const ()>,
}

impl<T> Drop for ReentrantReadGuard<'_, T> {
    fn drop(&mut self) {
        // SAFETY: this guard was constructed immediately after `lock_shared()`.
        unsafe { self.lock.raw.unlock_shared() };
    }
}

impl<T> ReentrantRwLock<T> {
    fn new(data: T) -> Self {
        Self {
            raw: RawRwLock::INIT,
            writer_owner: AtomicUsize::new(0),
            writer_depth: Cell::new(0),
            data: UnsafeCell::new(data),
        }
    }

    fn write(&self) -> ReentrantWriteGuard<'_, T> {
        let tid = current_thread_tag();
        if self.writer_owner.load(Ordering::Relaxed) == tid {
            self.writer_depth.set(self.writer_depth.get() + 1);
            return ReentrantWriteGuard {
                lock: self,
                _not_send: PhantomData,
            };
        }
        self.raw.lock_exclusive();
        self.writer_owner.store(tid, Ordering::Relaxed);
        self.writer_depth.set(1);
        ReentrantWriteGuard {
            lock: self,
            _not_send: PhantomData,
        }
    }

    fn try_read(&self) -> Option<ReentrantReadGuard<'_, T>> {
        let tid = current_thread_tag();
        if self.writer_owner.load(Ordering::Relaxed) == tid {
            return None;
        }
        self.raw.lock_shared();
        Some(ReentrantReadGuard {
            lock: self,
            _not_send: PhantomData,
        })
    }
}

/// Handle for accessing a [`DeviceState`] associated with a specific device.
pub struct ReentrantMutexDeviceHandle {
    lock: DeviceStateLock,
    device_id: DeviceId,
    /// The service type this transport reaches, as the state map keys it.
    type_id: TypeId,
    /// Its name, for the report when the state is already borrowed.
    type_name: &'static str,
    /// Builds the service on first use, since the map is filled lazily.
    init: fn(DeviceId) -> ReentrantMutexDeviceState,
}

/// The state for a service of type `S` on `device_id`, built on first use.
fn init_state<S: DeviceService>(device_id: DeviceId) -> ReentrantMutexDeviceState {
    let service = S::init(device_id);
    let utilities = service.utilities();
    ReentrantMutexDeviceState {
        service: Some(Box::new(service)),
        utilities,
    }
}

impl DeviceHandleSpec for ReentrantMutexDeviceHandle {
    const BLOCKING: bool = true;

    fn insert<S: DeviceService>(
        device_id: DeviceId,
        service: S,
    ) -> Result<Self, ServiceCreationError> {
        Self::insert::<S>(device_id, service).map_err(ServiceCreationError::new)
    }

    fn new<S: DeviceService>(device_id: DeviceId) -> Self {
        Self::locate::<S>(device_id)
    }

    fn try_get<S: DeviceService>(device_id: DeviceId) -> Option<Self> {
        let lock = {
            let global = GLOBAL.lock();
            global
                .state
                .as_ref()
                .and_then(|state| state.states.get(&device_id))
                .cloned()?
        };
        let state = lock.lock.write();
        // SAFETY: `state` holds the exclusive lock and no inner `&mut` exists.
        let present = unsafe {
            (&*state.lock.data.get())
                .map
                .contains_key(&TypeId::of::<S>())
        };
        core::mem::drop(state);
        if !present {
            return None;
        }
        Some(Self {
            lock,
            device_id,
            type_id: TypeId::of::<S>(),
            type_name: core::any::type_name::<S>(),
            init: init_state::<S>,
        })
    }

    fn device_id(&self) -> DeviceId {
        self.device_id
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        let state = self.lock.lock.write();
        // SAFETY: `state` holds the exclusive lock; `map` is never borrowed
        // across `(self.init)(self.device_id)` so reentrant init of another
        // service on the same device cannot alias `map`.
        let existing = unsafe {
            (&*state.lock.data.get())
                .map
                .get(&self.type_id)
                .map(|entry| entry.utilities.clone())
        };
        if let Some(utilities) = existing {
            return utilities;
        }
        let initialized = (self.init)(self.device_id);
        let utilities = initialized.utilities.clone();
        unsafe {
            let map = &mut (&mut *state.lock.data.get()).map;
            map.entry(self.type_id).or_insert(initialized);
        }
        utilities
    }

    fn flush_queue(&self) {}

    fn submit_blocking<'a, R: Send, T: FnOnce(&mut dyn Any) -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Result<R, super::CallError> {
        Ok(self.with_lock(task))
    }

    fn submit<T: FnOnce(&mut dyn Any) + Send + 'static>(&self, task: T) {
        self.with_lock(task);
    }

    unsafe fn try_submit_shared<'a, R: Send, T: FnOnce(&dyn Any) -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Option<Result<R, super::CallError>> {
        let guard = self.lock.lock.try_read()?;
        // SAFETY: `guard` holds the shared read lock on `self.lock.lock`, so no
        // exclusive writer exists on any thread, `map` is immutable, and every
        // initialized service entry has `service == Some(boxed)`. The caller
        // guarantees `task` only accesses concurrently sound fields via `&dyn Any`.
        let service_ref: &dyn Any = unsafe {
            let map = &(&*guard.lock.data.get()).map;
            let entry = map.get(&self.type_id)?;
            entry.service.as_deref()?
        };
        Some(Ok(task(service_ref)))
    }

    fn spawn<R: Send + 'static, T: FnOnce(&mut dyn Any) -> R + Send + 'static>(
        &self,
        task: T,
    ) -> SpawnedCall<R> {
        SpawnedCall::done(self.submit_blocking(task))
    }

    fn exclusive<R: Send, T: FnOnce() -> R + Send>(&self, task: T) -> Result<R, super::CallError> {
        let guard = self.lock_device();
        let result = task();
        core::mem::drop(guard);
        Ok(result)
    }
}

impl Clone for ReentrantMutexDeviceHandle {
    fn clone(&self) -> Self {
        Self {
            lock: self.lock.clone(),
            device_id: self.device_id,
            type_id: self.type_id,
            type_name: self.type_name,
            init: self.init,
        }
    }
}

/// Guard making sure only the locked device can be used.
pub struct DeviceGuard<'a> {
    _guard_mutex: Option<ReentrantWriteGuard<'a, DeviceStateMap>>,
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        self._guard_mutex = None;
    }
}

impl ReentrantMutexDeviceHandle {
    /// Creates a handle reaching a service of type `S` on the given device.
    ///
    /// Registers the device-type combination globally if needed.
    pub fn locate<S: DeviceService>(device: DeviceId) -> Self {
        DeviceStateLock::locate::<S>(device)
    }

    /// Inserts a new state associated with the device.
    ///
    /// # Returns
    ///
    /// An error if the device already has a registered state.
    pub fn insert<S: DeviceService>(
        device: DeviceId,
        state_new: S,
    ) -> Result<Self, alloc::string::String> {
        let lock = Self::locate::<S>(device);
        let id = TypeId::of::<S>();

        let state = lock.lock.lock.write();
        // Check existence without retaining any reference to `map` across
        // `state_new.utilities()`, which is a service-provided callback that
        // may reentrantly access the registry on the same device.
        let already_registered = unsafe { (&*state.lock.data.get()).map.contains_key(&id) };
        if already_registered {
            core::mem::drop(state);
            return Err(alloc::format!(
                "A server is still registered for device {device:?}"
            ));
        }
        let utilities = state_new.utilities();
        let any: Box<dyn Any + Send + 'static> = Box::new(state_new);
        // SAFETY: `state` holds the exclusive lock; the `&mut` reference is
        // confined to this block after `state_new.utilities()` has returned.
        let result = unsafe {
            let map = &mut (&mut *state.lock.data.get()).map;
            if map.contains_key(&id) {
                Err(alloc::format!(
                    "A server is still registered for device {device:?}"
                ))
            } else {
                map.insert(
                    id,
                    ReentrantMutexDeviceState {
                        service: Some(any),
                        utilities,
                    },
                );
                Ok(())
            }
        };
        core::mem::drop(state);
        result?;

        Ok(lock)
    }

    /// Locks the current device making sure this device can be used.
    pub fn lock_device(&self) -> DeviceGuard<'_> {
        let state = self.lock.lock.write();

        DeviceGuard {
            _guard_mutex: Some(state),
        }
    }

    /// Acquires exclusive mutable access to the state and passes it to `f`.
    ///
    /// The same device can lock multiple types at the same time.
    ///
    /// # Panics
    ///
    /// If the same state type is locked multiple times on the same thread.
    fn with_lock<R>(&self, f: impl FnOnce(&mut dyn Any) -> R) -> R {
        let key = self.type_id;
        let state = self.lock.lock.write();

        // Ensure the entry exists without holding a borrow of `map` across
        // `(self.init)(self.device_id)` in case `S::init` reentrantly accesses
        // another service on the same device.
        let needs_init = unsafe { !(&*state.lock.data.get()).map.contains_key(&key) };
        if needs_init {
            let initialized = (self.init)(self.device_id);
            unsafe {
                let map = &mut (&mut *state.lock.data.get()).map;
                map.entry(key).or_insert(initialized);
            }
        }

        // Take the entry out of the map. This gives us owned data with
        // no lifetime tied to the map borrow, so re-entrant calls for
        // different service types can access (and even resize) the map freely.
        //
        // SAFETY: `state` holds the exclusive lock on this thread and the `&mut`
        // borrow of `map` ends before `f` runs (and before any reentrant call).
        let entry = unsafe {
            let map = &mut (&mut *state.lock.data.get()).map;
            map.get_mut(&key).expect("initialized above").service.take()
        };

        let entry = entry.unwrap_or_else(|| {
            panic!(
                "State {} is already borrowed by the current thread",
                self.type_name,
            )
        });

        // Put the entry back when `f` returns, and just the same when it
        // unwinds: a panic inside a task is the task's to report, not a
        // reason for every later call on this device to find the service
        // "already borrowed". The panic itself keeps propagating.
        let mut restore = Restore {
            data: &state.lock.data,
            key,
            entry: Some(entry),
        };

        f(&mut **restore.entry.as_mut().expect("taken back only on drop"))
    }
}

/// Returns a service taken out of its [`DeviceStateMap`] on drop, whether the
/// task holding it returned or unwound.
struct Restore<'a> {
    data: &'a UnsafeCell<DeviceStateMap>,
    key: TypeId,
    entry: Option<Box<dyn Any + Send>>,
}

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        let entry = self.entry.take().expect("restored once");
        // SAFETY: `Restore` is dropped while its enclosing `ReentrantWriteGuard`
        // is still alive on this thread, and no other borrow of `map` is active.
        unsafe {
            let map = &mut (&mut *self.data.get()).map;
            map.get_mut(&self.key).expect("Entry still exists").service = Some(entry);
        }
    }
}

static GLOBAL: spin::Mutex<DeviceLocator> = spin::Mutex::new(DeviceLocator { state: None });

#[derive(Default)]
struct DeviceLocatorState {
    states: HashMap<DeviceId, DeviceStateLock>,
}

struct DeviceLocator {
    state: Option<DeviceLocatorState>,
}

#[derive(Clone)]
struct DeviceStateLock {
    lock: Arc<ReentrantRwLock<DeviceStateMap>>,
}

struct DeviceStateMap {
    map: HashMap<TypeId, ReentrantMutexDeviceState>,
}

struct ReentrantMutexDeviceState {
    /// `None` means the state is currently borrowed by a `with_lock` call.
    service: Option<Box<dyn Any + Send + 'static>>,
    utilities: ServerUtilitiesHandle,
}

impl DeviceStateLock {
    fn locate<S: DeviceService>(device: DeviceId) -> ReentrantMutexDeviceHandle {
        let mut global = GLOBAL.lock();

        let locator_state = match &mut global.state {
            Some(state) => state,
            None => {
                global.state = Some(Default::default());
                global.state.as_mut().expect("Just created Option::Some")
            }
        };

        let lock = match locator_state.states.get(&device) {
            Some(value) => value.clone(),
            None => {
                let state = DeviceStateMap::new();

                let value = DeviceStateLock {
                    lock: Arc::new(ReentrantRwLock::new(state)),
                };

                locator_state.states.insert(device, value);
                locator_state
                    .states
                    .get(&device)
                    .expect("Just inserted the key/value")
                    .clone()
            }
        };

        ReentrantMutexDeviceHandle {
            lock,
            device_id: device,
            type_id: TypeId::of::<S>(),
            type_name: core::any::type_name::<S>(),
            init: init_state::<S>,
        }
    }
}

impl DeviceStateMap {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};

    macro_rules! make_service {
        ($name:ident) => {
            struct $name;
            impl DeviceService for $name {
                fn init(_: DeviceId) -> Self {
                    $name
                }
                fn utilities(&self) -> ServerUtilitiesHandle {
                    Arc::new(())
                }
            }
        };
    }

    make_service!(Svc1);
    make_service!(Svc2);
    make_service!(Svc3);
    make_service!(Svc4);
    make_service!(Svc5);
    make_service!(Svc6);
    make_service!(Svc7);
    make_service!(Svc8);

    /// Lock many service types on the same device to force `HashMap` resizes
    /// while earlier services are still locked. Pre-fix, `borrow_mut_split`
    /// transmuted a `RefMut` lifetime, and `HashMap` resize moved entries out
    /// from under those `RefMuts`. Miri can catch this use-after-free.
    #[test]
    fn test_many_services_reentrant_resize() {
        let device = DeviceId {
            type_id: 99,
            index_id: 99,
        };

        let h1 = ReentrantMutexDeviceHandle::new::<Svc1>(device);
        h1.with_lock(|_| {
            let h2 = ReentrantMutexDeviceHandle::new::<Svc2>(device);
            h2.with_lock(|_| {
                let h3 = ReentrantMutexDeviceHandle::new::<Svc3>(device);
                h3.with_lock(|_| {
                    let h4 = ReentrantMutexDeviceHandle::new::<Svc4>(device);
                    h4.with_lock(|_| {
                        let h5 = ReentrantMutexDeviceHandle::new::<Svc5>(device);
                        h5.with_lock(|_| {
                            let h6 = ReentrantMutexDeviceHandle::new::<Svc6>(device);
                            h6.with_lock(|_| {
                                let h7 = ReentrantMutexDeviceHandle::new::<Svc7>(device);
                                h7.with_lock(|_| {
                                    let h8 = ReentrantMutexDeviceHandle::new::<Svc8>(device);
                                    h8.with_lock(|_| {});
                                });
                            });
                        });
                    });
                });
            });
        });
    }

    struct ConcurrentSvc {
        counter: AtomicUsize,
    }

    impl DeviceService for ConcurrentSvc {
        fn init(_: DeviceId) -> Self {
            Self {
                counter: AtomicUsize::new(0),
            }
        }
        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::new(())
        }
    }

    /// Four threads enter `try_submit_shared` simultaneously and synchronize on
    /// a `Barrier(4)` inside the closure. If the handle serialized callers,
    /// this test would deadlock.
    #[test]
    fn test_try_submit_shared_runs_concurrently() {
        let device = DeviceId {
            type_id: 99,
            index_id: 101,
        };
        let handle = ReentrantMutexDeviceHandle::new::<ConcurrentSvc>(device);
        // Before initialization, try_submit_shared returns None.
        let uninit = unsafe { handle.try_submit_shared(|_| 1usize) };
        assert!(uninit.is_none());
        // Lazily initialize via exclusive submit.
        handle.with_lock(|_| {});

        let barrier = Arc::new(Barrier::new(4));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let h = handle.clone();
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let res = unsafe {
                        h.try_submit_shared(|any| {
                            let svc = any.downcast_ref::<ConcurrentSvc>().unwrap();
                            b.wait();
                            svc.counter.fetch_add(1, Ordering::Relaxed)
                        })
                    };
                    assert!(res.is_some());
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let total = handle.with_lock(|any| {
            any.downcast_ref::<ConcurrentSvc>()
                .unwrap()
                .counter
                .load(Ordering::Relaxed)
        });
        assert_eq!(total, 4);
    }

    /// Calling `try_submit_shared` from a thread that already holds `exclusive()`
    /// returns `None` immediately (no deadlock), allowing fallback to reentrant
    /// exclusive access.
    #[test]
    fn test_try_submit_shared_returns_none_under_exclusive() {
        let device = DeviceId {
            type_id: 99,
            index_id: 102,
        };
        let handle = ReentrantMutexDeviceHandle::new::<ConcurrentSvc>(device);
        handle.with_lock(|_| {});
        handle
            .exclusive(|| {
                let res = unsafe { handle.try_submit_shared(|_| 42usize) };
                assert!(res.is_none());
                // Reentrant exclusive access still works.
                let v = handle.with_lock(|any| {
                    any.downcast_ref::<ConcurrentSvc>()
                        .unwrap()
                        .counter
                        .fetch_add(1, Ordering::Relaxed)
                });
                assert_eq!(v, 0);
            })
            .unwrap();
        // After exclusive drops, try_submit_shared succeeds again.
        let res = unsafe {
            handle.try_submit_shared(|any| {
                any.downcast_ref::<ConcurrentSvc>()
                    .unwrap()
                    .counter
                    .load(Ordering::Relaxed)
            })
        };
        assert_eq!(res.unwrap().unwrap(), 1);
    }

    /// Compile-time assertion that exclusive/shared guards are thread-affine
    /// (`!Send`), preventing `Drop` from running on a different thread than the
    /// acquirer (which would race on `writer_depth: Cell<usize>` and unlock
    /// `RawRwLock` from the wrong thread).
    #[test]
    fn test_guards_are_not_send() {
        trait NotSendFallback {
            const IS_SEND: bool = false;
        }
        impl<T: ?Sized> NotSendFallback for T {}

        struct SendProbe<T: ?Sized>(PhantomData<T>);
        impl<T: Send + ?Sized> SendProbe<T> {
            const IS_SEND: bool = true;
        }

        const {
            assert!(SendProbe::<usize>::IS_SEND);
            assert!(!SendProbe::<ReentrantWriteGuard<'static, ()>>::IS_SEND);
            assert!(!SendProbe::<ReentrantReadGuard<'static, ()>>::IS_SEND);
            assert!(!SendProbe::<DeviceGuard<'static>>::IS_SEND);
        }
    }

    /// `insert()` must not retain any borrow of the device state map across
    /// `state_new.utilities()`, which may reentrantly register or access
    /// another service on the same device.
    #[test]
    fn test_insert_utilities_callback_may_reenter_registry() {
        struct ReentrantUtilitiesSvc {
            device: DeviceId,
        }

        impl DeviceService for ReentrantUtilitiesSvc {
            fn init(device: DeviceId) -> Self {
                Self { device }
            }

            fn utilities(&self) -> ServerUtilitiesHandle {
                // Reentrantly insert and access a sibling service on the same
                // device while `insert::<ReentrantUtilitiesSvc>` is running.
                let sibling = ReentrantMutexDeviceHandle::insert(self.device, Svc2)
                    .expect("sibling insert should succeed");
                sibling.with_lock(|_| {});
                Arc::new(())
            }
        }

        let device = DeviceId {
            type_id: 99,
            index_id: 103,
        };
        let handle = ReentrantMutexDeviceHandle::insert(device, ReentrantUtilitiesSvc { device })
            .expect("outer insert should succeed");
        handle.with_lock(|any| {
            let svc = any.downcast_ref::<ReentrantUtilitiesSvc>().unwrap();
            assert_eq!(svc.device, device);
        });
        assert!(ReentrantMutexDeviceHandle::try_get::<Svc2>(device).is_some());
    }
}
