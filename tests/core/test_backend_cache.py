"""Per-run backend cache ownership tests."""

from __future__ import annotations

from gallop.core.backends import active_run_cache, run_cache_scope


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
