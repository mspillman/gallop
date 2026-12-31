"""Multi-GPU backend unit tests using fake workers to stay CPU-only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import multigpu as multi_gpu
from gallop.api.metadata import (
    COMPILE_FALLBACK_NOTE,
    FALLBACK_NOTE_SEPARATOR,
    GEOMETRY_FUSED_FALLBACK_NOTE,
    RESTRAINTS_FUSED_FALLBACK_NOTE,
    intensity_fused_fallback_note,
)
from gallop.api.results import RunResult
from gallop.core.backends import state as backend_state
from gallop.core.backends.selector import Backend
from gallop.core.backends.state import BackendDomain
from gallop.optim.settings import Settings


class _FakeStructure:
    """Minimal structure stub accepting serialised attribute dictionaries."""

    def __init__(self) -> None:
        """Create an empty structure stub ready for attribute restoration."""
        self.attributes: dict[str, Any] | None = None

    def from_json(self, attributes: dict[str, Any], is_json: bool = False) -> None:
        """Record the serialised attributes and flag passed by a worker."""
        del is_json
        self.attributes = attributes


class _SerialisableStructure:
    """Minimal structure exposing dict-mode serialisation for task building."""

    def to_json(self, return_json: bool = False) -> dict[str, Any]:
        """Return a deterministic serialised structure dictionary."""
        del return_json
        return {"name": "test", "sg_number": 14}


def _settings() -> Settings:
    """Build small CPU reference settings for backend tests."""
    return Settings(backend=Backend.REFERENCE)


def test_run_gpu_worker_restores_structure_and_returns_device_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker restores the structure, slices inputs and tags its result with the device."""
    captured: dict[str, Any] = {}
    structures: list[_FakeStructure] = []
    empty_cache_calls: list[bool] = []

    def fake_crystal() -> _FakeStructure:
        """Create and record a fake worker-side structure."""
        structure = _FakeStructure()
        structures.append(structure)
        return structure

    def fake_minimise(
        structure: Any, external: np.ndarray, internal: np.ndarray, **settings: Any
    ) -> RunResult:
        """Capture worker inputs and return a synthetic typed result."""
        captured["structure"] = structure
        captured["external"] = external
        captured["internal"] = internal
        captured["args"] = settings
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0]),
            iteration=0,
        )

    monkeypatch.setattr(multi_gpu.crystal, "Crystal", fake_crystal)
    monkeypatch.setattr(multi_gpu.optim.local, "minimise", fake_minimise)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: empty_cache_calls.append(True),
    )
    settings = _settings()
    config = multi_gpu.WorkerConfig(
        structure_attributes={"name": "x"},
        settings=settings,
        n_reflections=2,
        dtype=torch.float64,
        learning_rate=0.25,
        save_trajectories=True,
        profile=True,
        step=3,
        use_progress_bar=True,
        verbose=True,
        dw_annealing_boost=7.5,
        dw_annealing_final_boost=2.25,
    )
    external = np.array([[1.0], [2.0], [3.0]])
    internal = np.array([[4.0], [5.0], [6.0]])
    task = multi_gpu.GpuTask(
        gpu=1, external=external[1:3], internal=internal[1:3], config=config
    )
    result = multi_gpu.run_gpu_worker(task)
    assert result.gpu == 1
    assert np.array_equal(result.result.external, external[1:3])
    assert np.array_equal(result.result.internal, internal[1:3])
    assert structures[0].attributes == {"name": "x"}
    assert captured["structure"] is structures[0]
    args = captured["args"]
    assert args["device"] == torch.device("cuda:1")
    assert args["settings"] == settings
    assert args["n_reflections"] == 2
    assert args["dtype"] is torch.float64
    assert args["learning_rate"] == 0.25
    assert args["save_trajectories"] is True
    assert args["save_cif"] is False
    assert args["use_progress_bar"] is True
    assert args["verbose"] is True
    assert args["profile"] is True
    assert args["step"] == 3
    assert args["dw_annealing_boost"] == pytest.approx(7.5)
    assert args["dw_annealing_final_boost"] == pytest.approx(2.25)
    assert empty_cache_calls == [True]


def test_build_tasks_splits_particles_with_ceil_semantics_and_config() -> None:
    """Task construction slices particles cumulatively with ceil semantics per device."""
    settings = _settings()
    backend = multi_gpu.MultiGpuBackend(
        devices=((0, 50.0), (1, 30.0), (2, 20.0)),
        n_reflections=7,
        dtype=torch.float32,
        learning_rate=0.05,
        save_trajectories=True,
        profile=True,
        step=2,
        use_progress_bar=True,
        verbose=True,
    )
    external = np.arange(20, dtype=np.float32).reshape(10, 2)
    internal = np.arange(30, dtype=np.float32).reshape(10, 3)
    tasks = backend.build_tasks(
        _SerialisableStructure(),
        external,
        internal,
        settings,
        dw_annealing_boost=4.25,
        dw_annealing_final_boost=1.25,
    )
    assert [task.gpu for task in tasks] == [0, 1, 2]
    # ceil(0.5 * 10) = 5, ceil(0.3 * 10) = 3, ceil(0.2 * 10) = 2.
    slices = [(0, 5), (5, 8), (8, 10)]
    for task, (start, end) in zip(tasks, slices, strict=True):
        assert np.array_equal(task.external, external[start:end])
        assert np.array_equal(task.internal, internal[start:end])
        config = task.config
        assert config.structure_attributes == {"name": "test", "sg_number": 14}
        assert config.settings == settings
        assert config.n_reflections == 7
        assert config.dtype is torch.float32
        assert config.learning_rate == 0.05
        assert config.save_trajectories is True
        assert config.profile is True
        assert config.step == 2
        assert config.verbose is True
        assert config.dw_annealing_boost == pytest.approx(4.25)
        assert config.dw_annealing_final_boost == pytest.approx(1.25)
    assert tasks[0].config.use_progress_bar is True
    assert tasks[1].config.use_progress_bar is False
    assert tasks[2].config.use_progress_bar is False


def test_build_tasks_preserves_cumulative_ceil_overflow_clipping() -> None:
    """Equal thirds can over-cover a non-divisible particle count; numpy slicing clips."""
    backend = multi_gpu.MultiGpuBackend(devices=((0, 33.3), (1, 33.3), (2, 33.4)))
    external = np.arange(10, dtype=np.float32).reshape(10, 1)
    tasks = backend.build_tasks(
        _SerialisableStructure(), external, external, _settings()
    )
    # ceil(3.33) = ceil(3.34) = 4, so slices are 0:4, 4:8 and 8:12 (clipped to 8:10).
    assert [task.external.shape[0] for task in tasks] == [4, 4, 2]
    assert all(task.config.dw_annealing_boost is None for task in tasks)
    assert all(task.config.dw_annealing_final_boost is None for task in tasks)


def test_build_tasks_keeps_ui_default_thirds_non_empty_with_three_particles() -> None:
    """Equal UI default thirds assign one particle to each device when three are available."""
    devices = tuple((index, 100.0 / 3.0) for index in range(3))
    backend = multi_gpu.MultiGpuBackend(devices=devices)
    external = np.arange(3, dtype=np.float32).reshape(3, 1)
    tasks = backend.build_tasks(
        _SerialisableStructure(), external, external, _settings()
    )
    assert [task.external.shape[0] for task in tasks] == [1, 1, 1]
    assert np.array_equal(np.concatenate([task.external for task in tasks]), external)


def test_build_tasks_quarter_split_keeps_all_six_particles_assigned() -> None:
    """Four 25 percent splits keep every task non-empty across six particles."""
    backend = multi_gpu.MultiGpuBackend(
        devices=((0, 25.0), (1, 25.0), (2, 25.0), (3, 25.0))
    )
    external = np.arange(6, dtype=np.float32).reshape(6, 1)
    tasks = backend.build_tasks(
        _SerialisableStructure(), external, external, _settings()
    )
    assert [task.external.shape[0] for task in tasks] == [2, 2, 1, 1]
    assert np.array_equal(np.concatenate([task.external for task in tasks]), external)


def test_build_tasks_rejects_fewer_particles_than_devices() -> None:
    """A split with fewer particles than devices fails with a clear error."""
    backend = multi_gpu.MultiGpuBackend(
        devices=((0, 100.0 / 3.0), (1, 100.0 / 3.0), (2, 100.0 / 3.0))
    )
    external = np.zeros((2, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="at least 3"):
        backend.build_tasks(_SerialisableStructure(), external, external, _settings())


def test_backend_minimise_maps_tasks_uses_pool_and_merges_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend maps its picklable worker over tasks and merges results in device order."""
    captured: dict[str, Any] = {}

    class _FakePool:
        """Pool stub recording mapped arguments and returning synthetic slice results."""

        def __init__(self) -> None:
            """Mark the pool as open."""
            self.closed = False
            self.joined = False

        def map(
            self, func: Any, tasks: list[multi_gpu.GpuTask]
        ) -> list[multi_gpu.GpuResult]:
            """Capture the worker callback and tasks and synthesize per-device results."""
            captured["func"] = func
            captured["tasks"] = tasks
            return [
                multi_gpu.GpuResult(
                    gpu=task.gpu,
                    result=RunResult(
                        external=task.external,
                        internal=task.internal,
                        chisqd=np.full(task.external.shape[0], task.gpu + 1.0),
                        iteration=99,
                        best_chisqd_with_h=float(task.gpu + 10),
                    ),
                )
                for task in tasks
            ]

        def close(self) -> None:
            """Mark the pool closed."""
            self.closed = True

        def join(self) -> None:
            """Mark the pool joined."""
            self.joined = True

    saved: dict[str, Any] = {}

    def fake_cif(
        structure: Any, result: RunResult, start_time: float, n_reflections: Any
    ) -> None:
        """Capture the merged CIF writer arguments without touching the filesystem."""
        saved.update(
            {
                "structure": structure,
                "result": result,
                "start_time": start_time,
                "n_reflections": n_reflections,
            }
        )

    monkeypatch.setattr(multi_gpu, "write_best_result_cif", fake_cif)
    settings = _settings()
    backend = multi_gpu.MultiGpuBackend(
        devices=((0, 50.0), (1, 50.0)), n_reflections=2, worker=multi_gpu.run_gpu_worker
    )
    external = np.arange(20, dtype=np.float32).reshape(10, 2)
    internal = np.arange(30, dtype=np.float32).reshape(10, 3)
    structure = _SerialisableStructure()
    pool = _FakePool()
    result = backend.minimise(
        3, structure, external, internal, settings, pool=pool, start_time=10.0
    )
    assert captured["func"] is multi_gpu.run_gpu_worker
    tasks = captured["tasks"]
    assert [task.gpu for task in tasks] == [0, 1]
    assert [task.external.shape[0] for task in tasks] == [5, 5]
    assert pool.closed is False
    assert pool.joined is False
    assert result.iteration == 3
    assert result.external.shape == (10, 2)
    assert result.internal.shape == (10, 3)
    assert result.chisqd.tolist() == [1.0] * 5 + [2.0] * 5
    assert result.best_chisqd_with_h == pytest.approx(10.0)
    assert saved["structure"] is structure
    assert saved["result"] is result
    assert saved["start_time"] == 10.0
    assert saved["n_reflections"] == 2


def test_backend_minimise_skips_cif_when_save_cif_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling save_cif keeps the backend from writing result files."""

    class _FakePool:
        """Pool stub returning synthetic per-task results."""

        def map(
            self, func: Any, tasks: list[multi_gpu.GpuTask]
        ) -> list[multi_gpu.GpuResult]:
            """Return typed results in task order."""
            del func
            return [
                multi_gpu.GpuResult(
                    gpu=task.gpu,
                    result=RunResult(
                        external=task.external,
                        internal=task.internal,
                        chisqd=np.ones(task.external.shape[0]),
                        iteration=0,
                    ),
                )
                for task in tasks
            ]

    def fail_cif(*args: Any, **kwargs: Any) -> None:
        """Raise if the CIF writer is called while saving is disabled."""
        del args, kwargs
        raise AssertionError("CIF writer must not be called when save_cif is false")

    monkeypatch.setattr(multi_gpu, "write_best_result_cif", fail_cif)
    backend = multi_gpu.MultiGpuBackend(devices=((0, 50.0), (1, 50.0)), save_cif=False)
    external = np.zeros((4, 1), dtype=np.float32)
    result = backend.minimise(
        1,
        _SerialisableStructure(),
        external,
        external,
        _settings(),
        pool=_FakePool(),
    )
    assert result.chisqd.shape == (4,)


def test_backend_minimise_owns_spawn_pool_when_none_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a supplied pool the backend creates, uses and closes a spawn pool."""
    captured: dict[str, Any] = {}

    class _FakePool:
        """Pool stub implementing map and lifecycle hooks."""

        def map(
            self, func: Any, tasks: list[multi_gpu.GpuTask]
        ) -> list[multi_gpu.GpuResult]:
            """Return typed results in task order."""
            del func
            return [
                multi_gpu.GpuResult(
                    gpu=task.gpu,
                    result=RunResult(
                        external=task.external,
                        internal=task.internal,
                        chisqd=np.ones(task.external.shape[0]),
                        iteration=0,
                    ),
                )
                for task in tasks
            ]

        def close(self) -> None:
            """Record that the backend closed its owned pool."""
            captured["closed"] = True

        def join(self) -> None:
            """Record that the backend joined its owned pool."""
            captured["joined"] = True

    class _FakeContext:
        """Spawn context stub returning the fake pool."""

        def Pool(self, processes: int) -> _FakePool:
            """Record the worker count and return the fake pool."""
            captured["processes"] = processes
            return _FakePool()

    monkeypatch.setattr(multi_gpu.mp, "get_context", lambda _method: _FakeContext())
    monkeypatch.setattr(multi_gpu, "write_best_result_cif", lambda *args: None)
    monkeypatch.setattr(multi_gpu.time, "time", lambda: 123.0)
    backend = multi_gpu.MultiGpuBackend(devices=((0, 60.0), (1, 40.0)))
    external = np.zeros((5, 1), dtype=np.float32)
    result = backend.minimise(
        1, _SerialisableStructure(), external, external, _settings()
    )
    assert captured["processes"] == 2
    assert captured["closed"] is True
    assert captured["joined"] is True
    assert result.external.shape == (5, 1)


def test_merge_results_selects_profile_po_and_best_fields() -> None:
    """Merging picks the lowest profile result, stacks MD factors and reduces best H chi-squared."""
    first = multi_gpu.GpuResult(
        gpu=0,
        result=RunResult(
            external=np.array([[1.0], [2.0]]),
            internal=np.array([[3.0], [4.0]]),
            chisqd=np.array([5.0, 6.0]),
            iteration=1,
            best_chisqd_with_h=4.0,
            profile_chisqd=2.5,
            calculated_profile=np.array([1.5, 2.5]),
            md_factor=np.array([[0.8], [0.9]]),
            po_axis=(0, 0, 1),
        ),
    )
    second = multi_gpu.GpuResult(
        gpu=1,
        result=RunResult(
            external=np.array([[7.0]]),
            internal=np.array([[8.0]]),
            chisqd=np.array([1.0]),
            iteration=2,
            best_chisqd_with_h=3.0,
            profile_chisqd=0.5,
            calculated_profile=np.array([0.25]),
            md_factor=np.array([[0.7]]),
            po_axis=(0, 1, 0),
        ),
    )
    merged = multi_gpu._merge_results([first, second], iteration=9)
    assert merged.iteration == 9
    assert merged.external.tolist() == [[1.0], [2.0], [7.0]]
    assert merged.internal.tolist() == [[3.0], [4.0], [8.0]]
    assert merged.chisqd.tolist() == [5.0, 6.0, 1.0]
    assert merged.best_chisqd_with_h == pytest.approx(3.0)
    assert merged.profile_chisqd == pytest.approx(0.5)
    assert merged.calculated_profile is not None
    assert merged.calculated_profile.tolist() == [0.25]
    assert merged.po_axis == (0, 0, 1)
    assert merged.md_factor is not None
    assert merged.md_factor.tolist() == [[0.8], [0.9], [0.7]]


def test_merge_results_leaves_optional_fields_unset_when_absent() -> None:
    """Merging without optional per-device fields leaves them as None."""
    slice_result = multi_gpu.GpuResult(
        gpu=0,
        result=RunResult(
            external=np.array([[1.0]]),
            internal=np.array([[2.0]]),
            chisqd=np.array([3.0]),
            iteration=0,
        ),
    )
    merged = multi_gpu._merge_results([slice_result], iteration=0)
    assert merged.best_chisqd_with_h is None
    assert merged.profile_chisqd is None
    assert merged.calculated_profile is None
    assert merged.po_axis is None
    assert merged.md_factor is None
    with pytest.raises(ValueError):
        multi_gpu._merge_results([], iteration=0)


def test_multi_gpu_backend_requires_at_least_one_device() -> None:
    """A backend with an empty device split is rejected at construction."""
    with pytest.raises(ValueError):
        multi_gpu.MultiGpuBackend(devices=())


def test_multi_gpu_backend_rejects_incomplete_device_weights() -> None:
    """Device weights must be strictly positive and sum to 100 percent."""
    with pytest.raises(ValueError, match="sum to 100"):
        multi_gpu.MultiGpuBackend(devices=((0, 50.0), (1, 40.0)))
    with pytest.raises(ValueError, match="positive"):
        multi_gpu.MultiGpuBackend(devices=((0, 120.0), (1, -20.0)))
    with pytest.raises(ValueError, match="positive"):
        multi_gpu.MultiGpuBackend(devices=((0, 0.0), (1, 100.0)))


def test_multi_gpu_backend_rejects_non_finite_device_weights() -> None:
    """NaN and infinite device weights fail validation instead of passing the sum check."""
    with pytest.raises(ValueError, match="finite"):
        multi_gpu.MultiGpuBackend(devices=((0, float("nan")), (1, float("nan"))))
    with pytest.raises(ValueError, match="finite"):
        multi_gpu.MultiGpuBackend(devices=((0, float("inf")), (1, float("nan"))))


def test_merge_results_preserves_optional_trajectory_loss_and_gradient_fields() -> None:
    """Merging concatenates per-slice trajectories/gradients, sums losses and merges metadata."""
    first = multi_gpu.GpuResult(
        gpu=0,
        result=RunResult(
            external=np.array([[1.0], [2.0]]),
            internal=np.array([[3.0], [4.0]]),
            chisqd=np.array([5.0, 6.0]),
            iteration=1,
            losses=np.array([2.0, 1.0]),
            gradients=[[np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])]],
            trajectories=[
                [
                    np.array([[1.0], [2.0]])[:, None],
                    np.array([[3.0], [4.0]])[:, None],
                    np.array([5.0, 6.0]),
                    np.array(2.0),
                ]
            ],
            metadata={"resolved_backend": "fused"},
        ),
    )
    second = multi_gpu.GpuResult(
        gpu=1,
        result=RunResult(
            external=np.array([[7.0]]),
            internal=np.array([[8.0]]),
            chisqd=np.array([1.0]),
            iteration=1,
            losses=np.array([1.0, 2.0]),
            gradients=[[np.array([[5.0]]), np.array([[6.0]])]],
            trajectories=[
                [
                    np.array([[7.0]])[:, None],
                    np.array([[8.0]])[:, None],
                    np.array([1.0]),
                    np.array(3.0),
                ]
            ],
            metadata={"device": "cuda:1"},
        ),
    )
    merged = multi_gpu._merge_results([first, second], iteration=1)
    assert merged.losses is not None and merged.losses.tolist() == [3.0, 3.0]
    assert merged.gradients is not None and merged.gradients[0][0].shape == (3, 1)
    assert merged.trajectories is not None
    assert merged.trajectories[0][2].tolist() == [5.0, 6.0, 1.0]
    assert merged.metadata["resolved_backend"] == "fused"
    assert merged.metadata["device"] == "cuda:1"


def test_run_gpu_worker_reports_compile_and_fused_fallback_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker reports actual fallback backends and flags for disabled fused and compile tiers."""

    def fake_minimise(
        structure: Any, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a synthetic result after backend fallbacks have occurred."""
        del structure, kwargs
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0]),
            iteration=0,
        )

    monkeypatch.setattr(multi_gpu.crystal, "Crystal", lambda: _FakeStructure())
    monkeypatch.setattr(multi_gpu.optim.local, "minimise", fake_minimise)
    monkeypatch.setattr(multi_gpu, "triton_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
    backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS)
    backend_state.disable_compilation()
    settings = Settings(
        backend="auto",
        allow_compile=True,
        restraints=(
            {
                "type": "distance",
                "atom1": "C1",
                "atom2": "O1",
                "value": 1.5,
                "weight": 0.5,
            },
        ),
    )
    config = multi_gpu.WorkerConfig(
        structure_attributes={"name": "x"},
        settings=settings,
        n_reflections=2,
    )
    external = np.zeros((2, 1), dtype=np.float32)
    task = multi_gpu.GpuTask(gpu=0, external=external, internal=external, config=config)
    result = multi_gpu.run_gpu_worker(task)
    metadata = result.result.metadata
    assert metadata["geometry_backend"] == "reference"
    assert metadata["intensities_backend"] == "reference"
    assert metadata["resolved_backend"] == "reference"
    assert metadata["geometry_fused_disabled"] is True
    assert metadata["intensities_fused_disabled"] is True
    assert metadata["fused_disabled"] is True
    assert metadata["restraints_fused_disabled"] is True
    assert metadata["compile_disabled"] is True
    assert metadata["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [
            GEOMETRY_FUSED_FALLBACK_NOTE,
            intensity_fused_fallback_note(Backend.REFERENCE),
            RESTRAINTS_FUSED_FALLBACK_NOTE,
            COMPILE_FALLBACK_NOTE,
        ]
    )


def test_run_gpu_worker_omits_restraint_note_without_restraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker without restraints keeps the disable flag but drops the restraint note."""

    def fake_minimise(
        structure: Any, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a synthetic result after backend fallbacks have occurred."""
        del structure, kwargs
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0]),
            iteration=0,
        )

    monkeypatch.setattr(multi_gpu.crystal, "Crystal", lambda: _FakeStructure())
    monkeypatch.setattr(multi_gpu.optim.local, "minimise", fake_minimise)
    monkeypatch.setattr(multi_gpu, "triton_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
    backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS)
    backend_state.disable_compilation()
    settings = Settings(backend="auto", allow_compile=True)
    config = multi_gpu.WorkerConfig(
        structure_attributes={"name": "x"},
        settings=settings,
        n_reflections=2,
    )
    external = np.zeros((2, 1), dtype=np.float32)
    task = multi_gpu.GpuTask(gpu=0, external=external, internal=external, config=config)
    result = multi_gpu.run_gpu_worker(task)
    metadata = result.result.metadata
    assert metadata["restraints_fused_disabled"] is True
    assert metadata["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [
            GEOMETRY_FUSED_FALLBACK_NOTE,
            intensity_fused_fallback_note(Backend.REFERENCE),
            COMPILE_FALLBACK_NOTE,
        ]
    )
    assert RESTRAINTS_FUSED_FALLBACK_NOTE not in metadata["fallback_note"]


def test_merge_results_combines_worker_fallback_flags_and_notes() -> None:
    """Merging worker results ORs disable flags and deduplicates fallback notes."""
    first = multi_gpu.GpuResult(
        gpu=0,
        result=RunResult(
            external=np.array([[1.0], [2.0]]),
            internal=np.array([[3.0], [4.0]]),
            chisqd=np.array([5.0, 6.0]),
            iteration=1,
            metadata={
                "geometry_backend": "reference",
                "intensities_backend": "compile",
                "geometry_fused_disabled": True,
                "fallback_note": "note a",
            },
        ),
    )
    second = multi_gpu.GpuResult(
        gpu=1,
        result=RunResult(
            external=np.array([[7.0]]),
            internal=np.array([[8.0]]),
            chisqd=np.array([1.0]),
            iteration=1,
            metadata={
                "geometry_backend": "fused",
                "intensities_backend": "reference",
                "compile_disabled": True,
                "fallback_note": FALLBACK_NOTE_SEPARATOR.join(["note b", "note a"]),
            },
        ),
    )
    merged = multi_gpu._merge_results([first, second], iteration=2)
    assert merged.metadata["geometry_backend"] == "reference"
    assert merged.metadata["intensities_backend"] == "reference"
    assert merged.metadata["resolved_backend"] == "reference"
    assert merged.metadata["geometry_fused_disabled"] is True
    assert merged.metadata["fused_disabled"] is True
    assert merged.metadata["compile_disabled"] is True
    assert merged.metadata["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        ["note a", "note b"]
    )
