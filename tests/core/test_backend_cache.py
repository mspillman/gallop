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
