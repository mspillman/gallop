"""Central backend failure, fallback, announce and compilation state tests."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from gallop.api import metadata as api_metadata
from gallop.core import geometry, intensities, restraints
from gallop.core.backends import BackendUnavailableError
from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import (
    active_run_cache,
    backend_cache,
    clear_process_caches,
    run_cache_scope,
)
from gallop.core.backends.state import (
    BackendAnnouncement,
    BackendDomain,
)


def _sentinel_callable(*args: Any, **kwargs: Any) -> torch.Tensor:
    """Return a fixed tensor as a stand-in compiled intensity callable."""
    del args, kwargs
    return torch.ones((1,), dtype=torch.float32)


def test_fused_disable_state_transitions_are_per_domain_and_one_time() -> None:
    """Fused disables are independent per domain and only the first failure claims the notice."""
    for domain in BackendDomain:
        assert backend_state.fused_disabled(domain) is False
    assert backend_state.mark_fused_disabled(BackendDomain.GEOMETRY) is True
    assert backend_state.mark_fused_disabled(BackendDomain.GEOMETRY) is False
    assert backend_state.fused_disabled(BackendDomain.GEOMETRY) is True
    assert backend_state.fused_disabled(BackendDomain.INTENSITIES) is False
    assert backend_state.fused_disabled(BackendDomain.RESTRAINTS) is False
    assert geometry.fused_disabled() is True
    assert intensities.fused_disabled() is False
    assert restraints.fused_disabled() is False
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    assert backend_state.fused_disabled(BackendDomain.GEOMETRY) is False
    assert backend_state.mark_fused_disabled(BackendDomain.GEOMETRY) is True


def test_concurrent_fused_failure_claims_notice_once() -> None:
    """Concurrent failures mark the tier disabled and only one thread logs the notice."""
    workers = 12
    barrier = threading.Barrier(workers)

    def worker() -> bool:
        """Wait for the race start and report whether this thread claimed the notice."""
        barrier.wait()
        return backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _index: worker(), range(workers)))
    assert sum(results) == 1
    assert backend_state.fused_disabled(BackendDomain.INTENSITIES) is True


def test_announce_once_is_thread_safe_and_resettable() -> None:
    """One-time informational announcements are claimed once and reset with backend state."""
    workers = 10
    barrier = threading.Barrier(workers)

    def worker() -> bool:
        """Wait for the race start and claim the geometry active notice."""
        barrier.wait()
        return backend_state.announce_once(BackendAnnouncement.GEOMETRY_FUSED_ACTIVE)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _index: worker(), range(workers)))
    assert sum(results) == 1
    assert backend_state.announce_once(BackendAnnouncement.INTENSITY_FAST_TRIG) is True
    backend_state.reset_backend_state()
    assert (
        backend_state.announce_once(BackendAnnouncement.GEOMETRY_FUSED_ACTIVE) is True
    )


def test_compiled_intensity_state_transitions_and_reset() -> None:
    """Compiled callable, mode, warm-up and disable flags transition coherently and reset."""
    initial = backend_state.compiled_intensities_state()
    assert initial.callable is None
    assert initial.mode is None
    assert initial.warmed is False
    assert initial.disabled is False
    backend_state.set_compiled_intensities(_sentinel_callable, "default")
    stored = backend_state.compiled_intensities_state()
    assert stored.callable is _sentinel_callable
    assert stored.mode == "default"
    assert backend_state.mark_compiled_warmed() is True
    assert backend_state.mark_compiled_warmed() is False
    assert backend_state.compiled_intensities_state().warmed is True
    backend_state.disable_compilation()
    assert backend_state.compilation_disabled() is True
    assert intensities.compilation_disabled() is True
    backend_state.clear_compiled_intensities()
    cleared = backend_state.compiled_intensities_state()
    assert cleared.callable is None
    assert cleared.mode is None
    backend_state.reset_compilation_state()
    reset = backend_state.compiled_intensities_state()
    assert reset.warmed is False
    assert reset.disabled is False
    assert intensities.compilation_disabled() is False


def test_compiled_intensities_guard_serialises_threads() -> None:
    """The compile guard prevents concurrent compiled-tier critical sections."""
    active = 0
    maximum_active = 0
    state_lock = threading.Lock()

    def worker() -> None:
        """Hold the compiled guard and record the maximum observed concurrency."""
        nonlocal active, maximum_active
        for _ in range(4):
            with backend_state.compiled_intensities_guard():
                with state_lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                time.sleep(0.001)
                with state_lock:
                    active -= 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _index: worker(), range(4)))
    assert maximum_active == 1


def test_concurrent_compile_dispatch_traces_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent compile-tier intensity calls share one trace and warm-up."""
    compile_calls: list[str] = []
    call_lock = threading.Lock()
    workers = 4
    barrier = threading.Barrier(workers)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Record compilation, pause, and return a fixed-output compiled callable."""
        del fn, mode, dynamic
        with call_lock:
            compile_calls.append("compile")
        time.sleep(0.02)

        def compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
            """Return a fixed intensity tensor for every thread."""
            del args, kwargs
            return torch.ones((2, 2), dtype=torch.float32)

        return compiled

    def worker() -> torch.Tensor:
        """Wait for the race start and run an explicit compile-tier intensity call."""
        barrier.wait()
        return intensities.calculate_intensities(inputs, coords, backend="compile")

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    inputs = SimpleNamespace(
        hkl=torch.zeros((3, 2), dtype=torch.float32),
        prefix_full=torch.ones((2, 1), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float32).unsqueeze(0),
        centrosymmetric=True,
    )
    coords = torch.zeros((2, 1, 3), dtype=torch.float32)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs = list(pool.map(lambda _index: worker(), range(workers)))
    assert [tuple(output.shape) for output in outputs] == [(2, 2)] * workers
    assert compile_calls == ["compile"]
    assert backend_state.compiled_intensities_state().warmed is True


def test_explicit_compile_revalidates_disable_inside_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit compile request fails if another thread disables compilation before the guard."""

    @contextmanager
    def racing_guard() -> Iterator[None]:
        """Simulate a concurrent compile failure before yielding the guard."""
        backend_state.disable_compilation()
        yield

    monkeypatch.setattr(backend_state, "compiled_intensities_guard", racing_guard)
    inputs = SimpleNamespace(
        hkl=torch.zeros((3, 2), dtype=torch.float32),
        prefix_full=torch.ones((2, 1), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float32).unsqueeze(0),
        centrosymmetric=True,
    )
    coords = torch.zeros((2, 1, 3), dtype=torch.float32)
    with pytest.raises(BackendUnavailableError, match="compilation is disabled"):
        intensities.calculate_intensities(inputs, coords, backend="compile")


def test_auto_compile_falls_back_when_disabled_before_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic selection falls through to reference if compilation is disabled before the guard."""

    @contextmanager
    def racing_guard() -> Iterator[None]:
        """Simulate a concurrent compile failure before yielding the guard."""
        backend_state.disable_compilation()
        yield

    sentinel = torch.full((2, 2), 3.0)

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Return a sentinel for the eager fallback path."""
        del args, kwargs
        return sentinel

    monkeypatch.setattr(backend_state, "compiled_intensities_guard", racing_guard)
    monkeypatch.setattr(intensities.backends, "is_cuda_tensor", lambda tensor: True)
    monkeypatch.setattr(
        intensities.backends,
        "intensities_unavailable_reason",
        lambda *args, **kwargs: "fused path unavailable in test",
    )
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    inputs = SimpleNamespace(
        hkl=torch.zeros((3, 2), dtype=torch.float32),
        prefix_full=torch.ones((2, 1), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float32).unsqueeze(0),
        centrosymmetric=True,
    )
    coords = torch.zeros((2, 1, 3), dtype=torch.float32)
    out = intensities.calculate_intensities(inputs, coords, backend="auto")
    assert torch.equal(out, sentinel)


def test_isolated_backend_state_preserves_active_run_caches() -> None:
    """Isolation resets process fallback caches but leaves the active run scope's caches intact."""
    with run_cache_scope():
        run_cache = active_run_cache("static")
        assert run_cache is not None
        run_cache["outer"] = "keep"
        with backend_state.isolated_backend_state():
            assert active_run_cache("static") is run_cache
            assert run_cache["outer"] == "keep"
            run_cache["inner"] = "also-keep"
        assert run_cache["outer"] == "keep"
        assert run_cache["inner"] == "also-keep"


def test_isolated_backend_state_resets_and_restores_state_and_caches() -> None:
    """The isolation scope starts clean and restores prior state and fallback caches."""
    clear_process_caches()
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    backend_state.set_compiled_intensities(_sentinel_callable, "default")
    backend_state.announce_once(BackendAnnouncement.GEOMETRY_FUSED_ACTIVE)
    process_cache = backend_cache("static")
    process_cache["outer"] = "keep"

    with backend_state.isolated_backend_state():
        assert backend_state.fused_disabled(BackendDomain.GEOMETRY) is False
        assert backend_state.compiled_intensities_state().callable is None
        assert backend_cache("static").get("outer") is None
        assert (
            backend_state.announce_once(BackendAnnouncement.GEOMETRY_FUSED_ACTIVE)
            is True
        )
        backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
        backend_cache("static")["inner"] = "temporary"

    assert backend_state.fused_disabled(BackendDomain.GEOMETRY) is True
    assert backend_state.fused_disabled(BackendDomain.INTENSITIES) is False
    assert backend_state.compiled_intensities_state().callable is _sentinel_callable
    assert (
        backend_state.announce_once(BackendAnnouncement.GEOMETRY_FUSED_ACTIVE) is False
    )
    assert backend_cache("static")["outer"] == "keep"
    assert "inner" not in backend_cache("static")


def test_metadata_disable_flags_follow_central_state_and_reset() -> None:
    """API metadata disable flags read the central state accessors and reset cleanly."""
    assert api_metadata.backend_disable_state() == {
        "geometry_fused_disabled": False,
        "intensities_fused_disabled": False,
        "restraints_fused_disabled": False,
        "compile_disabled": False,
    }
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS)
    backend_state.disable_compilation()
    assert api_metadata.backend_disable_state() == {
        "geometry_fused_disabled": True,
        "intensities_fused_disabled": False,
        "restraints_fused_disabled": True,
        "compile_disabled": True,
    }
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    backend_state.reset_compilation_state()
    assert api_metadata.backend_disable_state() == {
        "geometry_fused_disabled": False,
        "intensities_fused_disabled": False,
        "restraints_fused_disabled": False,
        "compile_disabled": False,
    }
