"""Per-run cache ownership helpers for accelerator backend state."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_RUN_CACHES: ContextVar[dict[str, dict[Any, Any]] | None] = ContextVar(
    "gallop_run_caches", default=None
)


@contextmanager
def run_cache_scope() -> Iterator[None]:
    """Create fresh per-run backend caches for the duration of one GALLOP run."""
    token = _RUN_CACHES.set({"static": {}, "fragment": {}, "cart": {}})
    try:
        yield
    finally:
        _RUN_CACHES.reset(token)


def active_run_cache(name: str) -> dict[Any, Any] | None:
    """Return the active per-run cache dictionary for a backend cache kind."""
    caches = _RUN_CACHES.get()
    if caches is None:
        return None
    return caches.setdefault(name, {})
