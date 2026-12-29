"""Thread-safe per-run and documented process-global fallback caches for backends.

Backend helpers executed inside :func:`run_cache_scope` receive caches owned by
that run and dropped when the scope exits. Calls made outside a run scope use
the explicit, bounded, thread-safe process-global fallback caches provided by
:class:`ProcessRunCache`. Cache values retain their keyed input tensors so
identity or data-pointer keys cannot be recycled while an entry is live.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_RUN_CACHE_BOUNDS: dict[str, int] = {
    "static": 4,
    "fragment": 8,
    "cart": 8,
    "restraint_validation": 8,
    "chisqd_static": 8,
    "capability": 8,
}


class RunCache(MutableMapping[Any, Any]):
    """Thread-safe bounded access-ordered cache dictionary owned by one GALLOP run."""

    def __init__(self, bound: int) -> None:
        """Create an empty cache with the supplied maximum entry count."""
        if bound <= 0:
            raise ValueError("run cache bound must be positive")
        self._bound = bound
        self._items: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.RLock()

    def __getitem__(self, key: Any) -> Any:
        """Return a cached value and mark it as most recently used."""
        with self._lock:
            value = self._items[key]
            self._items.move_to_end(key)
            return value

    def __setitem__(self, key: Any, value: Any) -> None:
        """Store a value and evict the least-recently-used entry when full."""
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._bound:
                self._items.popitem(last=False)

    def __delitem__(self, key: Any) -> None:
        """Delete one cached entry."""
        with self._lock:
            del self._items[key]

    def __iter__(self) -> Iterator[Any]:
        """Iterate cached keys in insertion/LRU order from a stable snapshot."""
        with self._lock:
            return iter(tuple(self._items))

    def __len__(self) -> int:
        """Return the current number of cached entries."""
        with self._lock:
            return len(self._items)

    def clear(self) -> None:
        """Drop all entries from the cache."""
        with self._lock:
            self._items.clear()

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the cache lock for an atomic compound read/validate/update sequence."""
        with self._lock:
            yield

    def snapshot(self) -> OrderedDict[Any, Any]:
        """Return a copy of the ordered entries for scoped save and restore."""
        with self._lock:
            return OrderedDict(self._items)

    def restore(self, items: Mapping[Any, Any]) -> None:
        """Replace entries from a snapshot while respecting the configured bound."""
        with self._lock:
            self._items = OrderedDict(items)
            while len(self._items) > self._bound:
                self._items.popitem(last=False)


class ProcessRunCache:
    """Explicit process-global fallback caches for calls outside a run scope.

    These per-kind bounded LRU caches are a cross-run convenience only; calls
    inside :func:`run_cache_scope` always receive that run's isolated caches.
    The fallback is explicit, thread-safe and bounded by
    :data:`_RUN_CACHE_BOUNDS`, with the same key discipline and tensor
    keepalive rules as run-scoped caches.
    """

    def __init__(self) -> None:
        """Create an empty holder for lazily created per-kind fallback caches."""
        self._lock = threading.Lock()
        self._caches: dict[str, RunCache] = {}

    def get(self, name: str) -> RunCache:
        """Return the process-global fallback cache for a known cache kind."""
        if name not in _RUN_CACHE_BOUNDS:
            raise KeyError(f"unknown backend cache kind {name!r}")
        with self._lock:
            cache = self._caches.get(name)
            if cache is None:
                cache = RunCache(_RUN_CACHE_BOUNDS[name])
                self._caches[name] = cache
            return cache

    def clear(self) -> None:
        """Drop all entries from every process-global fallback cache."""
        with self._lock:
            for cache in self._caches.values():
                cache.clear()

    def snapshot(self) -> dict[str, OrderedDict[Any, Any]]:
        """Return a copy of every process-global fallback cache's entries."""
        with self._lock:
            return {name: cache.snapshot() for name, cache in self._caches.items()}

    def restore(self, snapshot: Mapping[str, Mapping[Any, Any]]) -> None:
        """Restore process-global fallback cache entries from a snapshot."""
        with self._lock:
            for name, cache in self._caches.items():
                if name not in snapshot:
                    cache.clear()
            for name, items in snapshot.items():
                bound = _RUN_CACHE_BOUNDS.get(name)
                if bound is None:
                    raise KeyError(f"unknown backend cache kind {name!r}")
                target = self._caches.get(name)
                if target is None:
                    target = RunCache(bound)
                    self._caches[name] = target
                target.restore(items)


_RUN_CACHES: ContextVar[dict[str, RunCache] | None] = ContextVar(
    "gallop_run_caches", default=None
)
_PROCESS_CACHE = ProcessRunCache()


@contextmanager
def run_cache_scope() -> Iterator[None]:
    """Create fresh bounded per-run backend caches for the duration of one GALLOP run."""
    caches = {name: RunCache(bound) for name, bound in _RUN_CACHE_BOUNDS.items()}
    token = _RUN_CACHES.set(caches)
    try:
        yield
    finally:
        _RUN_CACHES.reset(token)


def active_run_cache(name: str) -> RunCache | None:
    """Return the active per-run cache dictionary for a backend cache kind."""
    caches = _RUN_CACHES.get()
    if caches is None:
        return None
    if name not in caches:
        if name not in _RUN_CACHE_BOUNDS:
            raise KeyError(f"unknown backend cache kind {name!r}")
        caches[name] = RunCache(_RUN_CACHE_BOUNDS[name])
    return caches[name]


def backend_cache(name: str) -> RunCache:
    """Return the active run cache, or the documented process-global fallback."""
    run_cache = active_run_cache(name)
    if run_cache is not None:
        return run_cache
    return _PROCESS_CACHE.get(name)


def clear_process_caches() -> None:
    """Drop all entries from the process-global fallback caches only."""
    _PROCESS_CACHE.clear()


def clear_backend_caches() -> None:
    """Drop entries from the process-global fallback and any active run caches."""
    _PROCESS_CACHE.clear()
    caches = _RUN_CACHES.get()
    if caches is not None:
        for cache in caches.values():
            cache.clear()


def snapshot_process_caches() -> dict[str, OrderedDict[Any, Any]]:
    """Return a copy of process-global fallback cache entries for isolation scopes."""
    return _PROCESS_CACHE.snapshot()


def restore_process_caches(snapshot: Mapping[str, Mapping[Any, Any]]) -> None:
    """Restore process-global fallback cache entries after an isolation scope."""
    _PROCESS_CACHE.restore(snapshot)
