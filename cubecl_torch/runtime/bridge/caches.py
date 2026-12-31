"""Thread-safe bounded snapshot and prepared-handle caches for the runtime bridge."""

import contextlib
import sys
import threading
from collections import deque


def _bridge_pkg():
    return sys.modules["cubecl_torch.runtime.bridge"]


class _BoundedSnapshotCache:
    """Bounded FIFO cache with lock-free immutable snapshot reads for
    free-threaded steady-state hits (replaces mutex-heavy ``lru_cache``)."""

    def __init__(self, maxsize=512):
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._data = {}
        self._order = deque()
        self._snap = {}

    def get_or_compute(self, key, compute):
        cached = self._snap.get(key)
        if cached is not None:
            return cached
        value = compute()
        with self._lock:
            existing = self._data.get(key)
            if existing is not None:
                return existing
            if len(self._data) >= self._maxsize:
                oldest = self._order.popleft()
                self._data.pop(oldest, None)
            self._data[key] = value
            self._order.append(key)
            self._snap = dict(self._data)
        return value

    def get(self, key, default=None):
        return self._snap.get(key, default)

    def pop(self, key, default=None):
        with self._lock:
            val = self._data.pop(key, default)
            if val is not default:
                with contextlib.suppress(ValueError):
                    self._order.remove(key)
                self._snap = dict(self._data)
            return val

    def cache_clear(self):
        with self._lock:
            self._data.clear()
            self._order.clear()
            self._snap = {}

    clear = cache_clear

    def __len__(self):
        return len(self._snap)


class _PreparedHandleCache:
    """Bounded FIFO prepared-handle cache with lock-free immutable snapshot
    reads, explicit release on eviction/teardown, and race-safe invalidation."""

    def __init__(self, device, maxsize=256):
        self._device = device
        self._maxsize = maxsize
        self._lock = threading.Lock()
        # Python 3.7+ dict preserves insertion order: O(1) FIFO over live keys
        # without a separate deque that could accumulate tombstones/duplicates.
        self._data = {}
        self._snap = {}

    def get(self, key):
        return self._snap.get(key)

    def put(self, key, handle_id, meta=None):
        """Stores ``(handle_id, meta)`` under ``key`` and returns the active
        ``(handle_id, meta)`` entry. Replaces any prior entry for ``key`` and
        releases superseded or FIFO-evicted handles outside the lock."""
        to_release = []
        entry = (handle_id, meta)
        with self._lock:
            existing = self._data.pop(key, None)
            if existing is not None and existing[0] != handle_id:
                to_release.append(existing[0])
            while len(self._data) >= self._maxsize:
                oldest_key = next(iter(self._data))
                evicted = self._data.pop(oldest_key)
                to_release.append(evicted[0])
            self._data[key] = entry
            self._snap = dict(self._data)
        for hid in to_release:
            _bridge_pkg().release_prepared(self._device, hid)
        return entry

    def put_if_absent(self, key, handle_id, meta=None):
        """Stores ``(handle_id, meta)`` only when ``key`` is not already live.

        Under free-threaded concurrent cold misses (or concurrent stale-handle
        retries), preserving the winning live handle and releasing the losing
        duplicate ``handle_id`` outside the lock ensures the winning thread's
        handle is never invalidated before it enters ``bridge_launch_prepared``.
        """
        to_release = []
        with self._lock:
            existing = self._data.get(key)
            if existing is not None:
                if existing[0] != handle_id:
                    to_release.append(handle_id)
                result = existing
            else:
                while len(self._data) >= self._maxsize:
                    oldest_key = next(iter(self._data))
                    evicted = self._data.pop(oldest_key)
                    to_release.append(evicted[0])
                result = (handle_id, meta)
                self._data[key] = result
                self._snap = dict(self._data)
        for hid in to_release:
            _bridge_pkg().release_prepared(self._device, hid)
        return result

    def invalidate(self, key, stale_handle_id):
        """Removes ``key`` only if it still maps to ``stale_handle_id``."""
        with self._lock:
            existing = self._data.get(key)
            if existing is not None and existing[0] == stale_handle_id:
                self._data.pop(key, None)
                self._snap = dict(self._data)

    def clear(self):
        with self._lock:
            handles = [entry[0] for entry in self._data.values()]
            self._data.clear()
            self._snap = {}
        for hid in handles:
            _bridge_pkg().release_prepared(self._device, hid)

    def __len__(self):
        return len(self._snap)

    def __del__(self):
        with contextlib.suppress(AttributeError, KeyError, TypeError, OSError):
            self.clear()
