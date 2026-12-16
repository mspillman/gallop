"""Multi-GPU dispatcher unit tests using fake workers to stay CPU-only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import multigpu as multi_gpu
from gallop.api.results import RunResult
from gallop.optim.settings import Settings
from gallop.core.backends.selector import Backend


def test_multi_gpu_worker_slices_inputs_and_returns_device_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker slices particles, restores the structure and returns a device-keyed typed result."""

    class _FakeStructure:
        """Minimal structure stub accepting serialised JSON attributes."""

        source = "gsas"

        def from_json(self, attributes: dict[str, Any], is_json: bool = False) -> None:
            """Record the serialised structure attributes passed by the worker."""
            self.attributes = attributes

    captured: dict[str, Any] = {}

    def fake_minimise(
        structure: Any, external: np.ndarray, internal: np.ndarray, **settings: Any
    ) -> RunResult:
        """Return a synthetic typed result for the worker's particle slice."""
        captured.update(settings)
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0]),
            iteration=0,
        )

    monkeypatch.setattr(multi_gpu.crystal, "Crystal", _FakeStructure)
    monkeypatch.setattr(multi_gpu.optim.local, "minimise", fake_minimise)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    external = np.array([[1.0], [2.0], [3.0]])
    internal = np.array([[4.0], [5.0], [6.0]])
    settings = Settings(backend=Backend.REFERENCE)
    result = multi_gpu.multiGPU(
        0, 1, 3, external, internal, {"name": "x"}, settings, use_progress_bar=True
    )
    assert set(result) == {0}
    assert np.array_equal(result[0].external, external[1:3])
    assert np.array_equal(result[0].internal, internal[1:3])
    assert captured["device"] == torch.device("cuda:0")
    assert captured["settings"] == settings
    assert captured["use_progress_bar"] is True


def test_multi_gpu_minimise_wrapper_splits_work_and_combines_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The minimise wrapper constructs per-GPU slices, calls the pool and merges typed results."""
    captured: dict[str, Any] = {}

    class _FakeSwarm:
        """Minimal swarm carrying only the particle count needed for splitting."""

        n_particles = 10

    class _FakeStructure:
        """Minimal structure exposing dict-mode serialization for worker arguments."""

        source = "gsas"

        def to_json(self, return_json: bool = False) -> dict[str, int]:
            """Return a dummy structure dictionary."""
            return {"n": 1}

    class _FakePool:
        """Pool stub recording arguments and returning contiguous per-worker results."""

        def starmap(
            self, func: Any, args: list[tuple[Any, ...]]
        ) -> list[dict[int, RunResult]]:
            """Capture worker arguments and synthesize one typed result per worker call."""
            captured["args"] = args
            return [
                {
                    int(argument[0]): RunResult(
                        external=np.zeros((2, 1)),
                        internal=np.zeros((2, 1)),
                        chisqd=np.ones(2),
                        iteration=3,
                        best_chisqd_with_h=1.0,
                    )
                }
                for argument in args
            ]

    saved: dict[str, Any] = {}
    monkeypatch.setattr(multi_gpu.time, "time", lambda: 123.0)
    monkeypatch.setattr(
        multi_gpu,
        "save_CIF_of_best_result",
        lambda *args, **kwargs: saved.update({"called": True}),
    )
    settings = Settings(backend=Backend.REFERENCE)
    result = multi_gpu.minimise(
        3,
        _FakeStructure(),
        _FakeSwarm(),
        np.zeros((10, 1)),
        np.zeros((10, 1)),
        [[0, 50.0], [1, 50.0]],
        settings,
        n_reflections=2,
        pool=_FakePool(),
        start_time=10.0,
    )
    args = captured["args"]
    assert [a[0] for a in args] == [0, 1]
    assert [(a[1], a[2]) for a in args] == [(0, 5), (5, 10)]
    assert all(a[6] == settings for a in args)
    assert result.iteration == 3
    assert result.external.shape == (4, 1)
    assert result.chisqd.shape == (4,)
    assert result.best_chisqd_with_h == pytest.approx(1.0)
    assert saved["called"] is True
