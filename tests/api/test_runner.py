"""Runner orchestration-loop, reporter, cache and dispatch tests on CPU."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import runner as runner_module
from gallop.api.results import RunResult
from gallop.api.runner import Runner
from gallop.config import DistanceRestraint, RunRequest, RunSettings
from gallop.core.backends import BackendUnavailableError, active_run_cache
from gallop.optim.settings import Settings


def _settings(**overrides: Any) -> RunSettings:
    """Build small CPU reference settings for Runner tests."""
    base = {
        "run": {
            "n_GALLOP_runs": 1,
            "n_GALLOP_iters": 1,
            "device": "cpu",
            "seed": 123,
        },
        "structure": {"ignore_H_atoms": True},
        "optimiser": {
            "find_lr": False,
            "n_LO_iters": 1,
            "n_cooldown": 1,
            "learning_rate_schedule": "constant",
            "lr": 0.01,
        },
        "pso": {"n_swarms": 1, "swarm_size": 300},
        "backend": {"backend": "reference", "allow_compile": False},
    }
    for section, values in overrides.items():
        base[section] = {**base[section], **values}
    return RunSettings(**base)


def _request(data_dir: Path, **overrides: Any) -> RunRequest:
    """Build a small Famotidine RunRequest for Runner tests."""
    return RunRequest(
        data_file=str(data_dir / "Famotidine.sdi"),
        source="DASH",
        zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
        settings=_settings(**overrides),
        save_cif=False,
        save_trajectories=True,
    )


class _RecordingReporter:
    """Reporter capturing progress updates and warnings for assertions."""

    def __init__(self) -> None:
        """Create empty event and warning lists."""
        self.updates: list[Any] = []
        self.warnings: list[str] = []

    def progress(self, update: Any) -> None:
        """Record one progress update."""
        self.updates.append(update)

    def warn(self, message: str) -> None:
        """Record one warning message."""
        self.warnings.append(message)


def test_runner_executes_loop_reports_updates_and_records_metadata(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small real run emits before/after updates, honours save_cif=False and records metadata."""
    monkeypatch.chdir(tmp_path)
    reporter = _RecordingReporter()
    runner = Runner(_request(data_dir), reporter=reporter)
    assert runner.metadata["resolved_backend"] == "reference"
    assert runner.metadata["geometry_backend"] == "reference"
    assert runner.metadata["intensities_backend"] == "reference"
    assert runner.metadata["device"] == "cpu"
    assert runner.metadata["seed"] == 123
    assert runner.metadata["torch_version"] == torch.__version__
    assert "tolerances" in runner.metadata
    result = runner.run()
    assert isinstance(result, RunResult)
    assert result.chisqd.shape == (300,)
    assert result.external.shape[0] == 300
    assert result.internal.shape[0] == 300
    assert result.metadata["resolved_backend"] == "reference"
    assert len(reporter.updates) == 2
    assert reporter.updates[0].result is None
    assert reporter.updates[1].result is result
    assert reporter.updates[0].message == "Run 1 of 1, GALLOP iteration 1 of 1"
    assert list(tmp_path.iterdir()) == []


class _FakeSwarm:
    """Minimal swarm stub with deterministic initial and update positions."""

    instances: list["_FakeSwarm"] = []

    def __init__(self, **kwargs: Any) -> None:
        """Store construction arguments and initialise mutable swarm state."""
        self.kwargs = kwargs
        self.n_particles = int(kwargs["n_particles"])
        self.crystal = kwargs["Crystal"]
        if self.crystal.total_external_degrees_of_freedom is None:
            self.crystal.get_total_degrees_of_freedom(verbose=False)
        external_dof = self.crystal.total_external_degrees_of_freedom
        internal_dof = self.crystal.total_internal_degrees_of_freedom
        self.initial_external = np.zeros(
            (self.n_particles, external_dof), dtype=np.float32
        )
        self.initial_internal = np.zeros(
            (self.n_particles, internal_dof), dtype=np.float32
        )
        self.best_chisqd = np.arange(1, self.n_particles + 1, dtype=np.float32)
        self.velocity = np.ones((self.n_particles, 1), dtype=np.float32)
        self.updates: list[tuple[float, np.ndarray]] = []
        _FakeSwarm.instances.append(self)

    def get_initial_positions(self, MDB: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic initial particle positions."""
        del MDB
        return self.initial_external.copy(), self.initial_internal.copy()

    def update_position(
        self, result: RunResult, verbose: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Record the result and return shifted positions."""
        del verbose
        self.updates.append((float(np.min(result.chisqd)), result.chisqd.copy()))
        external = np.asarray(result.external) + 1.0
        internal = np.asarray(result.internal) + 0.5
        self.initial_external = external
        self.initial_internal = internal
        return external, internal


def test_runner_runs_all_runs_resets_shadowing_and_randomises_worst(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs reset shadowing, toggle it at the configured iteration and randomise worst particles."""
    _FakeSwarm.instances.clear()
    captured_settings: list[Settings] = []
    cache_objects: list[dict[Any, Any]] = []

    def fake_minimise(
        structure: Any,
        *,
        external: np.ndarray,
        internal: np.ndarray,
        settings: Settings,
        run: int,
        **kwargs: Any,
    ) -> RunResult:
        """Record per-iteration settings and active cache identity and return a typed result."""
        del structure, kwargs
        captured_settings.append(settings)
        cache = active_run_cache("static")
        assert cache is not None
        cache_objects.append(cache)
        cache["marker"] = len(captured_settings)
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.arange(1, external.shape[0] + 1, dtype=np.float32) + run,
            iteration=run,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        run={"n_GALLOP_runs": 2, "n_GALLOP_iters": 3},
        optimiser={"torsion_shadowing": True, "shadow_iters": 2},
        pso={
            "swarm_size": 4,
            "n_swarms": 1,
            "randomise_worst": True,
            "randomise_freq": 1,
        },
    )
    reporter = _RecordingReporter()
    runner = Runner(request, reporter=reporter)
    result = runner.run()
    assert result.iteration == 2
    assert len(runner.results) == 2
    assert [len(group) for group in runner.results] == [3, 3]
    assert [settings.torsion_shadowing for settings in captured_settings] == [
        True,
        True,
        False,
        True,
        True,
        False,
    ]
    # Caches are shared across iterations of one run and fresh for the next, then dropped.
    assert cache_objects[0] is cache_objects[1] is cache_objects[2]
    assert cache_objects[3] is cache_objects[4] is cache_objects[5]
    assert cache_objects[0] is not cache_objects[3]
    assert active_run_cache("static") is None
    assert len(reporter.updates) == 12
    assert _FakeSwarm.instances[-1].velocity is not None


def test_runner_dispatches_multigpu_when_particle_division_is_available(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner selects the multi-GPU path, owns the pool, and merges through its result."""
    _FakeSwarm.instances.clear()
    captured: dict[str, Any] = {}

    class _FakePool:
        """Pool stub tracking close/join calls."""

        def __init__(self, processes: int) -> None:
            """Record the requested worker count."""
            captured["processes"] = processes
            self.closed = False

        def close(self) -> None:
            """Mark the pool closed."""
            self.closed = True
            captured["closed"] = True

        def join(self) -> None:
            """Mark the pool joined."""
            captured["joined"] = True

    class _FakeContext:
        """Multiprocessing context returning the fake pool."""

        def Pool(self, processes: int) -> _FakePool:
            """Create the fake pool with the requested process count."""
            return _FakePool(processes)

    def fake_dispatch(
        self: Any,
        iteration: int,
        structure: Any,
        external: np.ndarray,
        internal: np.ndarray,
        settings: Settings,
        *,
        pool: Any = None,
        start_time: float | None = None,
    ) -> RunResult:
        """Record multi-GPU backend dispatch arguments and return a merged result."""
        del structure, settings, start_time
        captured.update(
            {
                "backend": self,
                "iteration": iteration,
                "external": external,
                "internal": internal,
                "pool": pool,
            }
        )
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=iteration,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner_module, "_cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(runner_module.mp, "get_context", lambda _method: _FakeContext())
    monkeypatch.setattr(runner_module.MultiGpuBackend, "minimise", fake_dispatch)
    settings = _settings(
        run={
            "device": "multi",
            "particle_division": [[0, 50.0], [1, 50.0]],
        },
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
            save_trajectories=True,
            profile=True,
            step=3,
            use_progress_bar=True,
            verbose=True,
        )
    )
    assert runner.use_multi_gpu is True
    assert runner.device == torch.device("cuda:0")
    result = runner.run()
    assert result.chisqd.shape == (4,)
    assert result.metadata["resolved_backend"] == "reference"
    assert captured["processes"] == 2
    assert captured["closed"] is True
    assert captured["joined"] is True
    assert captured["pool"] is not None
    backend = captured["backend"]
    assert backend is runner.multi_gpu_backend
    assert backend.devices == ((0, 50.0), (1, 50.0))
    assert backend.n_reflections == runner.n_reflections
    assert backend.learning_rate == pytest.approx(0.01)
    assert backend.save_trajectories is True
    assert backend.profile is True
    assert backend.step == 3
    assert backend.use_progress_bar is True
    assert backend.verbose is True
    assert backend.save_cif is False
    assert backend.worker.__module__ == "gallop.api.multigpu"


def test_runner_warns_on_hydrogen_torsion_and_applies_restraints(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hydrogen-torsion Z-matrices warn and disable H filtering; configured restraints are added."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        runner_module,
        "read_fragment",
        lambda _filename: SimpleNamespace(H_atom_torsion_defs=True),
    )
    reporter = _RecordingReporter()
    settings = _settings(
        optimiser={
            "restraints": [
                DistanceRestraint(atom1="S2", atom2="C3", value=2.0, weight=0.5)
            ]
        }
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
        ),
        reporter=reporter,
    )
    assert reporter.warnings
    assert "hydrogen atoms" in reporter.warnings[0]
    assert runner.structure.ignore_H_atoms is False
    assert len(runner.structure.distance_restraints) == 1


def test_runner_cpu_auto_backend_resolves_reference_without_compiling(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default automatic CPU backend resolves to reference and never calls torch.compile."""
    monkeypatch.chdir(tmp_path)
    compile_calls: list[str] = []

    def unexpected_compile(*args: Any, **kwargs: Any) -> Any:
        """Record and fail if CPU automatic selection attempts to compile."""
        del args, kwargs
        compile_calls.append("compile")
        raise AssertionError("CPU automatic selection must not compile")

    monkeypatch.setattr(torch, "compile", unexpected_compile)
    settings = _settings(
        backend={"backend": "auto", "allow_compile": True},
        pso={"n_swarms": 1, "swarm_size": 16},
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
            save_trajectories=False,
        )
    )
    assert runner.metadata["geometry_backend"] == "reference"
    assert runner.metadata["intensities_backend"] == "reference"
    assert runner.metadata["resolved_backend"] == "reference"
    result = runner.run()
    assert result.chisqd.shape == (16,)
    assert compile_calls == []


def test_runner_refreshes_metadata_when_compile_self_disables_mid_run(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compile backend that disables itself mid-run reports the reference fallback in metadata."""
    _FakeSwarm.instances.clear()

    def fake_minimise(
        structure: Any,
        *,
        external: np.ndarray,
        internal: np.ndarray,
        run: int,
        **kwargs: Any,
    ) -> RunResult:
        """Disable the compile tier mid-run and return a typed result."""
        del structure, kwargs
        monkeypatch.setattr(runner_module.intensities_core, "_compile_disabled", True)
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=run,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        backend={
            "backend": "auto",
            "intensities_backend": "compile",
            "allow_compile": True,
        },
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(request)
    assert runner.metadata["geometry_backend"] == "reference"
    assert runner.metadata["intensities_backend"] == "compile"
    assert runner.metadata["resolved_backend"] == "reference+compile"
    result = runner.run()
    assert result.metadata["requested_backend"] == "auto"
    assert result.metadata["intensities_backend"] == "reference"
    assert result.metadata["resolved_backend"] == "reference"
    assert "fallback" in result.metadata["fallback_note"]
    assert runner.metadata["intensities_backend"] == "reference"
    assert runner.metadata["resolved_backend"] == "reference"


def test_runner_rejects_explicit_fused_backend_on_cpu(data_dir: Path) -> None:
    """An explicit fused backend that cannot run on CPU fails during Runner setup."""
    request = RunRequest(
        data_file=str(data_dir / "Famotidine.sdi"),
        source="DASH",
        zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
        settings=_settings(
            run={"device": "cpu"},
            backend={"backend": "fused", "allow_compile": False},
        ),
        save_cif=False,
    )
    with pytest.raises(BackendUnavailableError):
        Runner(request)


def test_runner_uses_learning_rate_search_when_enabled(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabling find_lr runs the search and passes the selected rate into minimise."""
    _FakeSwarm.instances.clear()
    captured_rates: list[float] = []

    def fake_find_lr(
        structure: Any, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return a fixed learning-rate search result."""
        del structure, kwargs
        return (
            np.array([0.01, 0.02]),
            np.array([5.0, 2.0]),
            0.75,
            0.015,
        )

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Record the learning rate passed to minimise and return a typed result."""
        del structure
        captured_rates.append(float(kwargs["learning_rate"]))
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(
        runner_module.local_optimiser, "find_learning_rate", fake_find_lr
    )
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        optimiser={"find_lr": True, "find_lr_auto_mult": True},
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(request)
    runner.run()
    assert runner.learning_rate == pytest.approx(0.015)
    assert captured_rates == [pytest.approx(0.015)]


def test_runner_explicit_non_multi_device_ignores_particle_division(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CPU/CUDA single-device request never dispatches to multi-GPU despite divisions."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=_settings(
                run={
                    "device": "cpu",
                    "particle_division": [[0, 50.0], [1, 50.0]],
                }
            ),
            save_cif=False,
        )
    )
    assert runner.use_multi_gpu is False


def test_runner_warns_and_falls_back_when_multi_gpu_devices_are_insufficient(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Insufficient GPUs for the requested split warns and uses single-device execution."""
    reporter = _RecordingReporter()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(runner_module, "_cuda_arch", lambda _device: "sm_fake")
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=_settings(
                run={
                    "device": "multi",
                    "particle_division": [[0, 50.0], [1, 50.0]],
                }
            ),
            save_cif=False,
        ),
        reporter=reporter,
    )
    assert runner.use_multi_gpu is False
    assert any("falling back" in message for message in reporter.warnings)


def test_runner_explicit_cuda_on_unavailable_host_raises_clear_error(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requesting CUDA when unavailable fails with a clear ValueError during setup."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        Runner(
            RunRequest(
                data_file=str(data_dir / "Famotidine.sdi"),
                source="DASH",
                zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
                settings=_settings(run={"device": "cuda:0"}),
                save_cif=False,
            )
        )
