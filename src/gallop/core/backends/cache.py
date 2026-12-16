"""Per-run cache ownership helpers for accelerator backend state."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_RUN_CACHE_BOUNDS: dict[str, int] = {
    "static": 4,
    "fragment": 8,
    "cart": 8,
}


class RunCache(MutableMapping[Any, Any]):
    """Bounded access-ordered cache dictionary owned by one GALLOP run."""

    def __init__(self, bound: int) -> None:
        """Create an empty cache with the supplied maximum entry count."""
        if bound <= 0:
            raise ValueError("run cache bound must be positive")
        self._bound = bound
        self._items: OrderedDict[Any, Any] = OrderedDict()

    def __getitem__(self, key: Any) -> Any:
        """Return a cached value and mark it as most recently used."""
        value = self._items[key]
        self._items.move_to_end(key)
        return value

    def __setitem__(self, key: Any, value: Any) -> None:
        """Store a value and evict the least-recently-used entry when full."""
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self._bound:
            self._items.popitem(last=False)

    def __delitem__(self, key: Any) -> None:
        """Delete one cached entry."""
        del self._items[key]

    def __iter__(self) -> Iterator[Any]:
        """Iterate cached keys in insertion/LRU order."""
        return iter(self._items)

    def __len__(self) -> int:
        """Return the current number of cached entries."""
        return len(self._items)

    def clear(self) -> None:
        """Drop all entries from the cache."""
        self._items.clear()


_RUN_CACHES: ContextVar[dict[str, RunCache] | None] = ContextVar(
    "gallop_run_caches", default=None
)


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
