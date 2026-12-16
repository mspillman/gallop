"""Spawn round-trip tests for the multi-GPU backend configuration and callbacks."""

from __future__ import annotations

import multiprocessing as mp
import pickle
from typing import Any

import numpy as np
import pytest

from gallop.api import multigpu as multi_gpu
from gallop.api.results import RunResult
from gallop.core.backends import active_run_cache, run_cache_scope
from gallop.core.backends.selector import Backend
from gallop.optim.settings import Settings


class _SerialisableStructure:
    """Minimal structure exposing dict-mode serialisation for spawn tasks."""

    def to_json(self, return_json: bool = False) -> dict[str, Any]:
        """Return a deterministic serialised structure dictionary."""
        del return_json
        return {"name": "spawn", "sg_number": 14}


def _spawn_fake_worker(task: multi_gpu.GpuTask) -> multi_gpu.GpuResult:
    """Execute in a spawned worker and return a synthetic result for the task slice."""
    if active_run_cache("static") is not None:
        raise RuntimeError("worker received a live backend cache handle")
    if not isinstance(task.config.settings, Settings):
        raise RuntimeError("worker did not receive frozen Settings configuration")
    if task.config.structure_attributes.get("name") != "spawn":
        raise RuntimeError("worker did not receive the serialised structure")
    count = task.external.shape[0]
    return multi_gpu.GpuResult(
        gpu=task.gpu,
        result=RunResult(
            external=task.external,
            internal=task.internal,
            chisqd=np.full(count, float(task.gpu + 1), dtype=np.float32),
            iteration=7,
            best_chisqd_with_h=float(task.gpu + 2),
        ),
    )


def test_backend_config_and_callback_spawn_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Picklable backend configuration and callback cross a real spawn pool and merge."""
    saved: dict[str, Any] = {}

    def fake_cif(
        structure: Any, result: RunResult, start_time: float, n_reflections: Any
    ) -> None:
        """Capture the merged CIF writer arguments without writing to disk."""
        saved.update(
            {
                "structure": structure,
                "result": result,
                "start_time": start_time,
                "n_reflections": n_reflections,
            }
        )

    monkeypatch.setattr(multi_gpu, "write_best_result_cif", fake_cif)
    settings = Settings(backend=Backend.REFERENCE)
    backend = multi_gpu.MultiGpuBackend(
        devices=((0, 50.0), (1, 50.0)),
        n_reflections=3,
        learning_rate=0.05,
        worker=_spawn_fake_worker,
    )
    default_backend = multi_gpu.MultiGpuBackend(devices=((0, 100.0),))
    external = np.arange(8, dtype=np.float32).reshape(4, 2)
    internal = np.arange(12, dtype=np.float32).reshape(4, 3)
    structure = _SerialisableStructure()
    context = mp.get_context("spawn")
    with context.Pool(1) as pool:
        echoed = pool.apply(pickle.loads, (pickle.dumps(backend),))
        echoed_default = pool.apply(pickle.loads, (pickle.dumps(default_backend),))
        with run_cache_scope():
            cache = active_run_cache("static")
            assert cache is not None
            cache["sentinel"] = object()
            result = backend.minimise(
                5,
                structure,
                external,
                internal,
                settings,
                pool=pool,
                start_time=12.0,
            )
    assert echoed == backend
    assert echoed.worker is _spawn_fake_worker
    assert echoed_default == default_backend
    assert echoed_default.worker is multi_gpu.run_gpu_worker
    assert result.iteration == 5
    assert result.external.tolist() == external.tolist()
    assert result.internal.tolist() == internal.tolist()
    assert result.chisqd.tolist() == [1.0, 1.0, 2.0, 2.0]
    assert result.best_chisqd_with_h == pytest.approx(2.0)
    assert saved["structure"] is structure
    assert saved["result"] is result
    assert saved["start_time"] == 12.0
    assert saved["n_reflections"] == 3


def test_closure_worker_callback_is_rejected_by_pickle() -> None:
    """A closure callback violates the spawn contract and cannot be pickled."""
    sentinel = 1

    def local_worker(task: multi_gpu.GpuTask) -> multi_gpu.GpuResult:
        """Closure callback capturing a local variable; not spawn-picklable."""
        del task
        raise RuntimeError(f"unreachable {sentinel}")

    backend = multi_gpu.MultiGpuBackend(devices=((0, 100.0),), worker=local_worker)
    with pytest.raises((AttributeError, pickle.PicklingError, TypeError)):
        pickle.dumps(backend)
