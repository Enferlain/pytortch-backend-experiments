mod base;

pub use base::*;

use crate::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
use core::any::Any;

#[cfg(feature = "std")]
#[allow(dead_code)]
mod channel;

#[cfg(feature = "std")]
mod placement;

#[cfg(feature = "std")]
pub use placement::ProcessCpus;

#[cfg(feature = "std")]
mod exit;

#[allow(dead_code)]
mod mutex;

#[cfg(feature = "std")]
#[allow(dead_code)]
mod reentrant;

#[cfg(all(feature = "std", multi_threading))]
mod selected;

#[cfg(all(feature = "std", multi_threading))]
pub use selected::{Transport, TransportFixed, set_transport, transport};

#[cfg(all(feature = "std", multi_threading))]
type Inner = selected::SelectedDeviceHandle;
// type Inner = mutex::MutexDeviceHandle;
#[cfg(all(feature = "std", not(multi_threading)))]
type Inner = reentrant::ReentrantMutexDeviceHandle;
#[cfg(all(not(feature = "std"), not(multi_threading)))]
type Inner = mutex::MutexDeviceHandle;

/// A handle to one service, reached as `S`.
///
/// `S` is the concrete service for a handle built with [`insert`](Self::insert)
/// or [`new`](Self::new), and a trait object for one built with
/// [`seen_as`](Self::seen_as). Either way the service lives where the
/// transport `I` put it; the handle only knows how to see it as `S`.
pub struct DeviceHandle<S: ?Sized, I: DeviceHandleSpec = Inner> {
    handle: I,
    service: ServiceId,
    cast: fn(&mut dyn Any) -> &mut S,
    cast_ref: fn(&dyn Any) -> &S,
}

impl<S: ?Sized, I: DeviceHandleSpec> Clone for DeviceHandle<S, I> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
            service: self.service,
            cast: self.cast,
            cast_ref: self.cast_ref,
        }
    }
}

/// The state the transport holds is `S`, or the registry is broken.
fn downcast<S: 'static>(state: &mut dyn Any) -> &mut S {
    state
        .downcast_mut::<S>()
        .expect("State type mismatch in the device registry")
}

/// Shared counterpart to [`downcast`].
fn downcast_ref<S: 'static>(state: &dyn Any) -> &S {
    state
        .downcast_ref::<S>()
        .expect("State type mismatch in the device registry")
}

#[allow(missing_docs)]
impl<S: DeviceService, I: DeviceHandleSpec> DeviceHandle<S, I> {
    pub fn insert(device_id: DeviceId, service: S) -> Result<Self, ServiceCreationError> {
        Ok(Self {
            handle: I::insert::<S>(device_id, service)?,
            service: ServiceId::of::<S>(device_id),
            cast: downcast::<S>,
            cast_ref: downcast_ref::<S>,
        })
    }

    pub fn new(device_id: DeviceId) -> Self {
        Self {
            handle: I::new::<S>(device_id),
            service: ServiceId::of::<S>(device_id),
            cast: downcast::<S>,
            cast_ref: downcast_ref::<S>,
        }
    }

    /// Returns a handle to an already-initialized `S` on `device_id`, or `None` when none is
    /// registered.
    ///
    /// # Guarantees
    ///
    /// Never initializes `S`, spawns a runner, or panics when the service is closed or exiting.
    pub fn try_get(device_id: DeviceId) -> Option<Self> {
        I::try_get::<S>(device_id).map(|handle| Self {
            handle,
            service: ServiceId::of::<S>(device_id),
            cast: downcast::<S>,
            cast_ref: downcast_ref::<S>,
        })
    }

    /// Stops serving `S` on `device_id` now, though handles to it remain, and drops it on its
    /// runner.
    ///
    /// Everything queued ahead of the close runs; every call after it is answered an error
    /// ([`CallError::is_closed`]) instead of reaching the service, and `S` is not started on
    /// the device again. Other services on the same runner keep serving.
    ///
    /// Not needed at process exit: every service the threaded transport starts is closed then on
    /// its own, ahead of the exit teardown of the libraries it loaded, and leaked rather than
    /// dropped, since dropping it would run the runtime's teardown alongside its libraries'.
    ///
    /// # Errors
    ///
    /// When called from inside a call on the service's own runner, which holds the service, or
    /// when the runner does not reach the close in time. The service may still be serving.
    pub fn close(device_id: DeviceId) -> Result<(), ServiceCloseError> {
        I::close::<S>(device_id)
    }

    /// Drops `S` on `device_id` on its runner, once everything queued ahead of it has run. The
    /// next handle to `S` starts it anew; the device's other services, another runtime's on a
    /// colliding [`DeviceId`] included, keep serving.
    ///
    /// Only the threaded transport releases; any other keeps `S`.
    ///
    /// # Assumptions
    ///
    /// Nothing holds a handle to `S` on `device_id`.
    ///
    /// # Errors
    ///
    /// When called from inside a call on the service's own runner, which holds the service, or
    /// when the runner does not reach the release in time. The service may still be serving.
    pub fn release(device_id: DeviceId) -> Result<(), ServiceCloseError> {
        I::release::<S>(device_id)
    }
}

#[allow(missing_docs)]
impl<S: ?Sized + 'static, I: DeviceHandleSpec> DeviceHandle<S, I> {
    /// Whether every handle of this transport blocks; see [`blocks`](Self::blocks)
    /// for a given handle.
    pub const fn is_blocking() -> bool {
        I::BLOCKING
    }

    /// Whether this handle's calls block the current thread: a non-blocking call
    /// has run when it returns.
    pub fn blocks(&self) -> bool {
        self.handle.blocks()
    }

    /// The same service, seen as `T`: `cast` and `cast_ref` turn the state this
    /// handle already reaches into a `T`, once per task, on the thread that runs it.
    pub fn seen_as<T: ?Sized>(
        self,
        cast: fn(&mut dyn Any) -> &mut T,
        cast_ref: fn(&dyn Any) -> &T,
    ) -> DeviceHandle<T, I> {
        DeviceHandle {
            handle: self.handle,
            service: self.service,
            cast,
            cast_ref,
        }
    }

    pub fn device_id(&self) -> DeviceId {
        self.handle.device_id()
    }

    /// The service this handle reaches: its device and its concrete type,
    /// whatever it is seen as.
    pub fn service_id(&self) -> ServiceId {
        self.service
    }

    pub fn utilities(&self) -> ServerUtilitiesHandle {
        self.handle.utilities()
    }

    pub fn submit_blocking<'a, R: Send, T: FnOnce(&mut S) -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Result<R, CallError> {
        let cast = self.cast;
        self.handle.submit_blocking(move |state| task(cast(state)))
    }

    pub fn submit<T: FnOnce(&mut S) + Send + 'static>(&self, task: T) {
        let cast = self.cast;
        self.handle.submit(move |state| task(cast(state)))
    }

    /// Runs `task` with shared (`&S`) access when the transport supports
    /// concurrent shared reads on the calling thread. Returns `None` when the
    /// caller should fall back to exclusive access.
    ///
    /// # Safety
    ///
    /// The caller must guarantee:
    /// - `task` only accesses fields of `S` that are sound to access
    ///   concurrently from multiple threads through `&S`.
    /// - `task` does not re-enter any handle operation (`submit`,
    ///   `submit_blocking`, `try_submit_shared`, `exclusive`, `utilities`, or
    ///   `try_get`) on the same device while holding the shared read lock, which
    ///   would deadlock on a non-reentrant read lock.
    pub unsafe fn try_submit_shared<'a, R: Send, T: FnOnce(&S) -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Option<Result<R, CallError>> {
        let cast_ref = self.cast_ref;
        // SAFETY: caller upholds `DeviceHandleSpec::try_submit_shared` contract.
        unsafe {
            self.handle
                .try_submit_shared(move |state| task(cast_ref(state)))
        }
    }

    /// Runs `task` without waiting for it, so calls to several devices can run at once.
    pub fn spawn<R: Send + 'static, T: FnOnce(&mut S) -> R + Send + 'static>(
        &self,
        task: T,
    ) -> SpawnedCall<R> {
        let cast = self.cast;
        self.handle.spawn(move |state| task(cast(state)))
    }

    pub fn flush_queue(&self) {
        self.handle.flush_queue();
    }

    pub fn exclusive<R: Send, T: FnOnce() -> R + Send>(&self, task: T) -> Result<R, CallError> {
        self.handle.exclusive(task)
    }

    /// Stops the background runner threads for `device_id`, blocking until they
    /// exit. Queued tasks run before the threads stop. Live handles keep their
    /// runner alive, so all handles for the device should be dropped first.
    ///
    /// Only meaningful for handle implementations with background threads; a
    /// no-op otherwise.
    ///
    /// # Scope
    ///
    /// **This is device-wide, and `S` is ignored.** It shuts down every
    /// [`DeviceService`] registered on `device_id`, across both service stages, not
    /// only `S`. The type parameter selects the handle implementation to dispatch
    /// through, nothing more.
    ///
    /// [`DeviceId`] is not unique across runtimes either: `type_id` is assigned per
    /// runtime, so distinct backends can hand out the same id. Shutting down a
    /// device from one runtime can therefore tear down another runtime's services
    /// on the colliding id, and block while that runtime's handles are still live.
    pub fn shutdown(device_id: DeviceId) {
        I::shutdown(device_id)
    }
}

/// Shuts a device's runner down when dropped. Use [`DeviceFixture`] rather than
/// this directly: the guard alone still requires getting the device id and the
/// declaration order right.
#[cfg(test)]
struct ShutdownGuard {
    device_id: DeviceId,
    shutdown: fn(DeviceId),
}

#[cfg(test)]
impl Drop for ShutdownGuard {
    fn drop(&mut self) {
        (self.shutdown)(self.device_id);
    }
}

/// Hands out a device id no other test is using.
///
/// The channel implementation keys global registries by device id, and the whole
/// crate's tests share one binary, so a hardcoded id collides with whatever test
/// happens to run alongside: one test would shut down another's live runner.
#[cfg(test)]
fn next_test_device_id() -> DeviceId {
    use core::sync::atomic::{AtomicU16, Ordering};

    static NEXT: AtomicU16 = AtomicU16::new(0);

    DeviceId {
        type_id: 0,
        index_id: NEXT.fetch_add(1, Ordering::Relaxed),
    }
}

/// A handle on a device of its own, whose runner is shut down when the fixture drops.
///
/// This is the only correct way to spell the pattern, so it is the only one tests
/// should use. The three hazards are all handled structurally: the device id comes
/// from [`next_test_device_id`] so it cannot collide, the guard is created with it
/// so it cannot be forgotten, and `handle` is declared before `_guard` so it drops
/// first, meaning the shutdown never waits on a handle the fixture itself owns.
///
/// Handles a test creates on top of this one (a second service on the same device,
/// clones) must be locals declared *after* the fixture, which drop in reverse order
/// and so are gone before the shutdown runs.
#[cfg(test)]
pub(crate) struct DeviceFixture<H> {
    handle: H,
    _guard: ShutdownGuard,
    device_id: DeviceId,
}

#[cfg(test)]
impl<H> DeviceFixture<H> {
    pub(crate) fn new(build: fn(DeviceId) -> H, shutdown: fn(DeviceId)) -> Self {
        let device_id = next_test_device_id();

        Self {
            handle: build(device_id),
            _guard: ShutdownGuard {
                device_id,
                shutdown,
            },
            device_id,
        }
    }

    pub(crate) fn device_id(&self) -> DeviceId {
        self.device_id
    }
}

#[cfg(test)]
impl<H> core::ops::Deref for DeviceFixture<H> {
    type Target = H;

    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

#[cfg(test)]
mod tests_channel {
    type DeviceHandle<S> = super::DeviceHandle<S, channel::ChannelDeviceHandle>;

    include!("./tests.rs");
    include!("./tests_recursive.rs");
}

#[cfg(test)]
mod tests_mutex {
    type DeviceHandle<S> = super::DeviceHandle<S, mutex::MutexDeviceHandle>;

    include!("./tests.rs");
}

#[cfg(all(test, feature = "std", multi_threading))]
mod tests_selected {
    type DeviceHandle<S> = super::DeviceHandle<S, selected::SelectedDeviceHandle>;

    include!("./tests.rs");
    include!("./tests_recursive.rs");
    include!("./tests_selected.rs");
}

#[cfg(test)]
mod tests_reentrant {
    type DeviceHandle<S> = super::DeviceHandle<S, reentrant::ReentrantMutexDeviceHandle>;

    include!("./tests.rs");
    include!("./tests_recursive.rs");
}
