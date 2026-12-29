"""Per-run and process-global backend cache ownership, bounds and thread-safety tests."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from gallop.core.backends import active_run_cache, run_cache_scope
from gallop.core.backends.cache import (
    RunCache,
    backend_cache,
    clear_backend_caches,
    clear_process_caches,
)


def test_run_cache_scope_creates_fresh_dropped_caches() -> None:
    """A cache scope exposes fresh per-kind dictionaries and restores the previous context."""
    assert active_run_cache("static") is None
    with run_cache_scope():
        static_cache = active_run_cache("static")
        fragment_cache = active_run_cache("fragment")
        assert static_cache is not None and fragment_cache is not None
        assert active_run_cache("static") is static_cache
        static_cache["entry"] = 1
    assert active_run_cache("static") is None

    with run_cache_scope():
        new_static = active_run_cache("static")
        assert new_static is not None
        assert new_static is not static_cache
        assert new_static == {}

    with run_cache_scope():
        outer = active_run_cache("static")
        with run_cache_scope():
            inner = active_run_cache("static")
            assert inner is not outer
        assert active_run_cache("static") is outer


def test_run_cache_bounds_entries_with_lru_eviction() -> None:
    """Per-run caches keep the documented bound and evict least-recently-used entries."""
    with run_cache_scope():
        static_cache = active_run_cache("static")
        assert static_cache is not None
        for index in range(10):
            static_cache[index] = index
        assert len(static_cache) <= 4
        assert 9 in static_cache
        assert 0 not in static_cache
        _ = static_cache[9]
        static_cache[10] = 10
        assert 6 not in static_cache
        assert 10 in static_cache
        fragment_cache = active_run_cache("fragment")
        assert fragment_cache is not None
        for index in range(12):
            fragment_cache[index] = index
        assert len(fragment_cache) <= 8


def test_backend_cache_uses_run_scope_then_explicit_process_fallback() -> None:
    """Calls inside a run scope use that run's cache; outside calls use the bounded fallback."""
    clear_process_caches()
    process_cache = backend_cache("static")
    process_cache["entry"] = "process"
    assert active_run_cache("static") is None

    with run_cache_scope():
        scoped_cache = backend_cache("static")
        assert scoped_cache is not process_cache
        assert "entry" not in scoped_cache
        scoped_cache["entry"] = "run"
        assert active_run_cache("static") is scoped_cache
    assert backend_cache("static") is process_cache
    assert process_cache["entry"] == "process"


def test_process_fallback_cache_is_bounded_and_clearable() -> None:
    """The process-global fallback cache keeps its documented bound and clears explicitly."""
    clear_process_caches()
    process_cache = backend_cache("fragment")
    for index in range(12):
        process_cache[index] = index
    assert len(process_cache) <= 8
    assert 11 in process_cache
    assert 0 not in process_cache
    clear_backend_caches()
    assert len(process_cache) == 0


def test_clear_backend_caches_clears_active_scope_and_process_caches() -> None:
    """The combined clear helper empties both the process fallback and active run caches."""
    clear_process_caches()
    process_cache = backend_cache("static")
    process_cache["process"] = 1
    with run_cache_scope():
        scoped_cache = active_run_cache("static")
        assert scoped_cache is not None
        scoped_cache["run"] = 1
        clear_backend_caches()
        assert len(scoped_cache) == 0
        assert len(process_cache) == 0


def test_unknown_backend_cache_kind_raises_key_error() -> None:
    """Unknown cache kinds are rejected by the scoped and process fallback accessors."""
    with run_cache_scope():
        with pytest.raises(KeyError, match="unknown backend cache kind"):
            active_run_cache("missing")
    with pytest.raises(KeyError, match="unknown backend cache kind"):
        backend_cache("missing")


def test_run_cache_is_thread_safe_and_bounds_concurrent_writes() -> None:
    """Concurrent writes are serialised, bounded and never corrupt the cache."""
    cache = RunCache(16)

    def worker(worker_index: int) -> None:
        """Write a private key range from one worker thread."""
        for index in range(100):
            cache[(worker_index, index)] = index

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert len(cache) == 16
    assert len(list(cache)) == 16


def test_run_cache_locked_serialises_compound_updates() -> None:
    """The cache lock keeps a compound read-modify-write critical section exclusive."""
    cache = RunCache(4)
    active = 0
    maximum_active = 0
    state_lock = threading.Lock()

    def worker() -> None:
        """Observe whether two threads ever enter the locked block together."""
        nonlocal active, maximum_active
        for _ in range(5):
            with cache.locked():
                with state_lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                time.sleep(0.001)
                with state_lock:
                    active -= 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _index: worker(), range(4)))
    assert maximum_active == 1
