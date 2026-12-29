"""Thread-safe process-global backend failure, fallback and compilation state.

The geometry, intensity and restraint dispatchers share one process-global state
store for runtime fused/compile disables, one-time notices and the compiled
intensity callable. All reads and mutations are guarded by a re-entrant lock so
concurrent callers observe consistent state and emit each one-time notice once.
The compiled intensity tier is additionally serialised across threads to avoid
duplicate compilation/tracing and concurrent access to the shared compiled
callable. Tests and callers that need isolation can use
:func:`isolated_backend_state`, which snapshots and restores this state and the
documented process-global fallback caches without touching active per-run
caches, or :func:`reset_backend_state` for an unconditional reset.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, TypeVar

from torch import Tensor

from .cache import (
    clear_process_caches,
    restore_process_caches,
    snapshot_process_caches,
)
from .selector import BackendUnavailableError

_FusedResult = TypeVar("_FusedResult")


class BackendDomain(StrEnum):
    """Numerical domain whose fused tier can be disabled after a runtime failure."""

    GEOMETRY = "geometry"
    INTENSITIES = "intensities"
    RESTRAINTS = "restraints"


class BackendAnnouncement(StrEnum):
    """One-time informational backend notices emitted per process."""

    GEOMETRY_FUSED_ACTIVE = "geometry_fused_active"
    INTENSITY_FALLBACK_KERNEL = "intensity_fallback_kernel"
    INTENSITY_FAST_TRIG = "intensity_fast_trig"
    PROFILE_CHISQD_IDENTITY = "profile_chisqd_identity"


@dataclass(frozen=True, slots=True)
class CompiledIntensitiesState:
    """Immutable snapshot of the process-global compiled intensity tier state."""

    callable: Callable[..., Tensor] | None
    mode: str | None
    warmed: bool
    disabled: bool


@dataclass(frozen=True, slots=True)
class BackendStateSnapshot:
    """Immutable snapshot used by scoped state isolation and restoration."""

    fused_disabled: Mapping[BackendDomain, bool]
    fused_notice_sent: Mapping[BackendDomain, bool]
    announcements: frozenset[BackendAnnouncement]
    compiled: CompiledIntensitiesState


class _BackendStateStore:
    """Locked holder for every mutable process-global backend dispatch state field."""

    def __init__(self) -> None:
        """Create a clean store with no disabled tiers, notices or compiled callable."""
        self._lock = threading.RLock()
        self._fused_disabled: dict[BackendDomain, bool] = {
            domain: False for domain in BackendDomain
        }
        self._fused_notice_sent: dict[BackendDomain, bool] = {
            domain: False for domain in BackendDomain
        }
        self._announcements: set[BackendAnnouncement] = set()
        self._compiled_callable: Callable[..., Tensor] | None = None
        self._compiled_mode: str | None = None
        self._compile_warmed = False
        self._compile_disabled = False

    def lock(self) -> threading.RLock:
        """Return the re-entrant state lock for serialising compound operations."""
        return self._lock

    def fused_disabled(self, domain: BackendDomain) -> bool:
        """Return whether fused kernels for a domain are disabled."""
        with self._lock:
            return self._fused_disabled[domain]

    def mark_fused_disabled(self, domain: BackendDomain) -> bool:
        """Disable fused kernels for a domain and claim its one-time failure notice."""
        with self._lock:
            self._fused_disabled[domain] = True
            if self._fused_notice_sent[domain]:
                return False
            self._fused_notice_sent[domain] = True
            return True

    def announce_once(self, announcement: BackendAnnouncement) -> bool:
        """Claim a one-time informational notice, returning whether to log it now."""
        with self._lock:
            if announcement in self._announcements:
                return False
            self._announcements.add(announcement)
            return True

    def compiled_state(self) -> CompiledIntensitiesState:
        """Return an atomic snapshot of the compiled intensity tier state."""
        with self._lock:
            return CompiledIntensitiesState(
                callable=self._compiled_callable,
                mode=self._compiled_mode,
                warmed=self._compile_warmed,
                disabled=self._compile_disabled,
            )

    def set_compiled(self, compiled: Callable[..., Tensor], compile_mode: str) -> None:
        """Store the compiled intensity callable and the mode it was built for."""
        with self._lock:
            self._compiled_callable = compiled
            self._compiled_mode = compile_mode

    def clear_compiled(self) -> None:
        """Drop the cached compiled intensity callable and its mode."""
        with self._lock:
            self._compiled_callable = None
            self._compiled_mode = None

    def mark_compiled_warmed(self) -> bool:
        """Mark the compiled tier warmed, returning whether this was the first warm-up."""
        with self._lock:
            if self._compile_warmed:
                return False
            self._compile_warmed = True
            return True

    def disable_compilation(self) -> None:
        """Disable the compiled intensity tier for the rest of the process."""
        with self._lock:
            self._compile_disabled = True

    def compilation_disabled(self) -> bool:
        """Return whether the compiled intensity tier is disabled."""
        with self._lock:
            return self._compile_disabled

    def reset_fused(self, domain: BackendDomain | None = None) -> None:
        """Reset fused disable and failure-notice state for one or all domains."""
        with self._lock:
            domains = BackendDomain if domain is None else (domain,)
            for item in domains:
                self._fused_disabled[item] = False
                self._fused_notice_sent[item] = False

    def reset_compilation(self) -> None:
        """Reset the compiled callable, warm-up flag and compile disable flag."""
        with self._lock:
            self._compiled_callable = None
            self._compiled_mode = None
            self._compile_warmed = False
            self._compile_disabled = False

    def reset_all(self) -> None:
        """Reset every state field and one-time announcement to its clean default."""
        with self._lock:
            self.reset_fused()
            self._announcements.clear()
            self.reset_compilation()

    def snapshot(self) -> BackendStateSnapshot:
        """Return an immutable copy of all mutable backend state fields."""
        with self._lock:
            return BackendStateSnapshot(
                fused_disabled=MappingProxyType(dict(self._fused_disabled)),
                fused_notice_sent=MappingProxyType(dict(self._fused_notice_sent)),
                announcements=frozenset(self._announcements),
                compiled=self.compiled_state(),
            )

    def restore(self, snapshot: BackendStateSnapshot) -> None:
        """Replace all mutable backend state fields from a snapshot."""
        with self._lock:
            self._fused_disabled = dict(snapshot.fused_disabled)
            self._fused_notice_sent = dict(snapshot.fused_notice_sent)
            self._announcements = set(snapshot.announcements)
            self._compiled_callable = snapshot.compiled.callable
            self._compiled_mode = snapshot.compiled.mode
            self._compile_warmed = snapshot.compiled.warmed
            self._compile_disabled = snapshot.compiled.disabled


_STORE = _BackendStateStore()


def fused_disabled(domain: BackendDomain) -> bool:
    """Return whether the fused tier for a domain was disabled after a failure."""
    return _STORE.fused_disabled(domain)


def mark_fused_disabled(domain: BackendDomain) -> bool:
    """Disable fused kernels for a domain and return whether to emit the notice."""
    return _STORE.mark_fused_disabled(domain)


def announce_once(announcement: BackendAnnouncement) -> bool:
    """Return whether a one-time informational backend notice should be logged."""
    return _STORE.announce_once(announcement)


def compiled_intensities_state() -> CompiledIntensitiesState:
    """Return an atomic snapshot of the compiled intensity tier state."""
    return _STORE.compiled_state()


def set_compiled_intensities(
    compiled: Callable[..., Tensor], compile_mode: str
) -> None:
    """Store a compiled intensity callable and the mode it was built for."""
    _STORE.set_compiled(compiled, compile_mode)


def clear_compiled_intensities() -> None:
    """Drop the cached compiled intensity callable and its mode."""
    _STORE.clear_compiled()


def mark_compiled_warmed() -> bool:
    """Mark the compiled intensity tier warmed and return whether it was the first call."""
    return _STORE.mark_compiled_warmed()


def disable_compilation() -> None:
    """Disable the compiled intensity tier for the rest of the process."""
    _STORE.disable_compilation()


def compilation_disabled() -> bool:
    """Return whether the compiled intensity tier is disabled for this process."""
    return _STORE.compilation_disabled()


@contextmanager
def compiled_intensities_guard() -> Iterator[None]:
    """Serialise compile-tier construction, tracing, warm-up and forwards across threads.

    The guard intentionally spans the compiled forward itself, not only
    construction and warm-up. A compiled callable can be swapped when callers
    request a different ``compile_mode`` while another thread is using it, and
    PyTorch/Inductor compiled graph execution is not documented as safe for
    concurrent calls on the same callable instance. Normal GALLOP runs are
    single-threaded per process (multi-GPU uses worker processes), so the
    long-held lock costs no throughput on the supported execution path; it
    protects concurrent library callers and keeps one-time tracing, fallback
    disable state and mode changes deterministic.
    """
    with _STORE.lock():
        yield


def reset_fused_state(domain: BackendDomain | None = None) -> None:
    """Reset fused disable and failure-notice state for one or all domains."""
    _STORE.reset_fused(domain)


def reset_compilation_state() -> None:
    """Reset the compiled callable, warm-up flag and compile disable flag."""
    _STORE.reset_compilation()


def reset_backend_state() -> None:
    """Reset all backend failure, disable, announcement and compilation state."""
    _STORE.reset_all()


def snapshot_backend_state() -> BackendStateSnapshot:
    """Return an immutable snapshot of all backend state fields."""
    return _STORE.snapshot()


def restore_backend_state(snapshot: BackendStateSnapshot) -> None:
    """Restore all backend state fields from a snapshot."""
    _STORE.restore(snapshot)


@contextmanager
def isolated_backend_state() -> Iterator[None]:
    """Reset backend state and process fallback caches for a scope, restoring on exit.

    Active :func:`run_cache_scope` caches belong to the enclosing run and are
    deliberately preserved: isolation only resets the process-global state
    store and the documented process-global fallback caches.
    """
    state_snapshot = snapshot_backend_state()
    cache_snapshot = snapshot_process_caches()
    reset_backend_state()
    clear_process_caches()
    try:
        yield
    finally:
        restore_backend_state(state_snapshot)
        restore_process_caches(cache_snapshot)


def load_backend_module(name: str) -> Any:
    """Load a backend submodule by name, honouring package-level test overrides."""
    from importlib import import_module

    package = import_module("gallop.core.backends")
    try:
        return getattr(package, name)
    except AttributeError:
        return import_module(f"gallop.core.backends.{name}")


def execute_fused_tier(
    domain: BackendDomain,
    *,
    explicit_fused: bool,
    unavailable_label: str,
    load: Callable[[], Any],
    execute: Callable[[Any], _FusedResult],
    logger: logging.Logger,
    import_failure_log: str,
    run_failure_log: str,
    reraise_types: tuple[type[BaseException], ...] = (),
) -> tuple[bool, _FusedResult | None]:
    """Run one fused backend tier, handling lazy import and runtime fallbacks.

    Explicit fused requests surface import failures and backend ``Unsupported``
    errors as :class:`BackendUnavailableError`, and let unexpected runtime
    exceptions propagate. Automatic requests only disable the domain's fused
    tier (emitting the one-time warning) for import or unexpected runtime
    failures; ``Unsupported`` and ``reraise_types`` fall through without
    disabling the tier. Returns ``(True, result)`` on success and
    ``(False, None)`` when the caller should fall back to the next tier.
    """
    try:
        module = load()
    except Exception as exc:
        if explicit_fused:
            raise BackendUnavailableError(
                f"{unavailable_label} unavailable: {exc}"
            ) from exc
        if _STORE.mark_fused_disabled(domain):
            logger.warning(import_failure_log, exc)
        return False, None
    try:
        return True, execute(module)
    except Exception as exc:
        unsupported_type = getattr(module, "Unsupported", None)
        if isinstance(unsupported_type, type) and isinstance(exc, unsupported_type):
            if explicit_fused:
                raise BackendUnavailableError(
                    f"{unavailable_label} unavailable: {exc}"
                ) from exc
            return False, None
        if reraise_types and isinstance(exc, reraise_types):
            raise
        if explicit_fused:
            raise
        if _STORE.mark_fused_disabled(domain):
            logger.warning(run_failure_log, type(exc).__name__, exc)
        return False, None
