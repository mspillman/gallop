"""Runner orchestration-loop, reporter, cache and dispatch tests on CPU."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import runner as runner_module
from gallop.api.metadata import (
    COMPILE_FALLBACK_NOTE,
    FALLBACK_NOTE_SEPARATOR,
    GEOMETRY_FUSED_FALLBACK_NOTE,
    RESTRAINTS_FUSED_FALLBACK_NOTE,
    intensity_fused_fallback_note,
)
from gallop.api.results import RunResult
from gallop.api.runner import Runner, is_out_of_memory_error
from gallop.config import DistanceRestraint, RunRequest, RunSettings
from gallop.core.backends import (
    Backend,
    BackendDomain,
    BackendUnavailableError,
    active_run_cache,
)
from gallop.core.backends import state as backend_state
from gallop.optim.dw_annealing import dw_boost_from_sigma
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
        "calculation": {"reflection_percentage": 100.0},
        "pso": {"n_swarms": 1, "swarm_size": 300},
        "backend": {
            "backend": "reference",
            "allow_compile": False,
            "triton_block_mode": "manual",
            "intensity_triton_blocks": "default",
        },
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
        """Create empty event, warning and hook lists."""
        self.updates: list[Any] = []
        self.warnings: list[str] = []
        self.local_progress_updates: list[tuple[int, int, float]] = []
        self.learning_rate_results: list[Any] = []

    def progress(self, update: Any) -> None:
        """Record one progress update."""
        self.updates.append(update)

    def warn(self, message: str) -> None:
        """Record one warning message."""
        self.warnings.append(message)

    def local_progress(
        self, iteration: int, total_iterations: int, min_chisqd: float
    ) -> None:
        """Record one local-optimiser progress sample."""
        self.local_progress_updates.append((iteration, total_iterations, min_chisqd))

    def learning_rate(self, result: Any) -> None:
        """Record one completed learning-rate search."""
        self.learning_rate_results.append(result)


class _MinimalReporter:
    """Reporter implementing only the required progress and warning hooks."""

    def __init__(self) -> None:
        """Create empty update and warning lists."""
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
    result = runner.run()
    assert isinstance(result, RunResult)
    assert result.chisqd.shape == (300,)
    assert result.external.shape[0] == 300
    assert result.internal.shape[0] == 300
    assert result.metadata["resolved_backend"] == "reference"
    assert result.metadata["dw_annealing"]["enabled"] is False
    assert result.metadata["dw_annealing"]["active"] is False
    assert result.metadata["dw_annealing"]["boost"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing"]["final_boost"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing"]["sigma"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing"]["final_sigma"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_sigma"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_final_sigma"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_boost"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_final_boost"] == pytest.approx(0.0)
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
        settings = kwargs["settings"]
        self.n_particles = int(
            kwargs.get("n_particles", settings.swarm_size * settings.n_swarms)
        )
        self.crystal = kwargs["crystal"]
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

    def get_initial_positions(self, mdb: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic initial particle positions."""
        del mdb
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
        dw_annealing_boost: float = 0.0,
        dw_annealing_final_boost: float = 0.0,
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
                "dw_annealing_boost": dw_annealing_boost,
                "dw_annealing_final_boost": dw_annealing_final_boost,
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
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(runner_module.mp, "get_context", lambda _method: _FakeContext())
    monkeypatch.setattr(runner_module.MultiGpuBackend, "minimise", fake_dispatch)
    settings = _settings(
        run={
            "device": "multi",
            "particle_division": [[0, 50.0], [1, 50.0]],
        },
        calculation={
            "dw_annealing_enabled": True,
            "dw_annealing_start_sigma": 0.5,
            "dw_annealing_end_sigma": 0.2,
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
    assert captured["dw_annealing_boost"] == pytest.approx(dw_boost_from_sigma(0.5))
    assert captured["dw_annealing_final_boost"] == pytest.approx(
        dw_boost_from_sigma(0.2)
    )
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
    """Z-matrices are sorted; hydrogen-torsion warnings disable H filtering and restraints apply."""
    from types import SimpleNamespace

    added: list[str] = []
    real_add_zmatrix = runner_module.add_zmatrix

    def fake_add_zmatrix(target: Any, path: str, verbose: bool = True) -> None:
        """Record each sorted path and add the fixture fragment once for restraints."""
        added.append(path)
        if len(added) == 1:
            real_add_zmatrix(
                target, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=verbose
            )

    monkeypatch.setattr(
        runner_module,
        "read_fragment",
        lambda _filename: SimpleNamespace(H_atom_torsion_defs=True),
    )
    monkeypatch.setattr(runner_module, "add_zmatrix", fake_add_zmatrix)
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
            zmatrices=["c.zmatrix", "b.zmatrix", "a.zmatrix"],
            settings=settings,
            save_cif=False,
        ),
        reporter=reporter,
    )
    assert added == ["c.zmatrix", "b.zmatrix", "a.zmatrix"]
    assert reporter.warnings
    assert "hydrogen atoms" in reporter.warnings[0]
    assert runner.structure.ignore_H_atoms is False
    assert len(runner.structure.distance_restraints) == 1


def test_runner_adds_zmatrices_without_warning_when_hydrogen_removal_disabled(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With hydrogen removal disabled, Z-matrices are added without warnings or flipping."""
    from types import SimpleNamespace

    added: list[str] = []

    def fake_add_zmatrix(target: Any, path: str, verbose: bool = True) -> None:
        """Record one Z-matrix path added to the structure."""
        del target, verbose
        added.append(path)

    monkeypatch.setattr(
        runner_module,
        "read_fragment",
        lambda _filename: SimpleNamespace(H_atom_torsion_defs=True),
    )
    monkeypatch.setattr(runner_module, "add_zmatrix", fake_add_zmatrix)
    reporter = _RecordingReporter()
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=["b.zmatrix"],
            settings=_settings(structure={"ignore_H_atoms": False}),
            save_cif=False,
        ),
        reporter=reporter,
    )
    assert added == ["b.zmatrix"]
    assert runner.structure.ignore_H_atoms is False
    assert reporter.warnings == []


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
        backend_state.disable_compilation()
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
    assert result.metadata["fallback_note"] == COMPILE_FALLBACK_NOTE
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

    captured_find_lr: dict[str, Any] = {}

    def fake_find_lr(
        structure: Any, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Record search arguments and return a fixed learning-rate search result."""
        del structure
        captured_find_lr.update(kwargs)
        return runner_module.local_optimiser.LearningRateSweep(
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
    reporter = _RecordingReporter()
    runner = Runner(request, reporter=reporter)
    runner.run()
    assert runner.learning_rate == pytest.approx(0.015)
    assert captured_rates == [pytest.approx(0.015)]
    assert captured_find_lr["min_lr"] == -4
    assert captured_find_lr["max_lr"] == pytest.approx(float(np.log10(0.15)))
    assert callable(captured_find_lr["progress_callback"])
    assert runner.learning_rate_search is not None
    assert len(reporter.learning_rate_results) == 1
    reported = reporter.learning_rate_results[0]
    assert reported.trial_values.tolist() == [0.01, 0.02]
    assert reported.losses.tolist() == [5.0, 2.0]
    assert reported.multiplication_factor == pytest.approx(0.75)
    assert reported.learning_rate == pytest.approx(0.015)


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
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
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


def test_runner_multi_device_falls_back_to_cpu_when_no_devices_available(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multi-device request with zero CUDA devices warns and resolves a CPU device."""
    reporter = _RecordingReporter()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=_settings(
                run={"device": "multi", "particle_division": [[0, 100.0]]}
            ),
            save_cif=False,
        ),
        reporter=reporter,
    )
    assert runner.device == torch.device("cpu")
    assert runner.use_multi_gpu is False
    assert any("falling back" in message for message in reporter.warnings)


def test_runner_reflection_count_rounds_up_and_clamps(data_dir: Path) -> None:
    """The configured reflection percentage rounds up and never exceeds available hkl rows."""
    percentage = 25.0
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=_settings(calculation={"reflection_percentage": percentage}),
            save_cif=False,
        )
    )
    available = len(runner.structure.hkl)
    assert runner.n_reflections == min(int(np.ceil(available * 0.25)), available)


def test_runner_builds_swarm_from_frozen_pso_settings(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Swarm construction receives computed particle counts, inertia and typed settings."""
    _FakeSwarm.instances.clear()
    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    settings = _settings(
        pso={
            "n_swarms": 3,
            "swarm_size": 4,
            "global_update": True,
            "global_update_freq": 4,
            "inertia_type": "ranked",
            "inertia_bounds": (0.1, 0.5),
            "c1": 1.25,
            "c2": 1.75,
            "limit_velocity": False,
            "vmax": 0.5,
        }
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
        )
    )
    swarm = runner._make_swarm()
    kwargs = swarm.kwargs  # type: ignore[attr-defined]
    assert kwargs["settings"] is runner.settings
    assert kwargs["settings"].n_swarms == 3
    assert kwargs["settings"].swarm_size == 4
    assert kwargs["settings"].inertia_type == "ranked"
    assert kwargs["settings"].inertia_bounds == (0.1, 0.5)
    assert kwargs["settings"].c1 == 1.25
    assert kwargs["settings"].c2 == 1.75
    assert kwargs["settings"].limit_velocity is False
    assert kwargs["settings"].vmax == 0.5
    assert kwargs["settings"].global_update is True
    assert kwargs["settings"].global_update_freq == 4
    constant_settings = _settings(
        pso={
            "inertia_type": "constant",
            "inertia": 0.55,
            "n_swarms": 2,
            "swarm_size": 5,
        }
    )
    constant_runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=constant_settings,
            save_cif=False,
        )
    )
    constant_swarm = constant_runner._make_swarm()
    constant_kwargs = constant_swarm.kwargs  # type: ignore[attr-defined]
    assert constant_kwargs["settings"] is constant_runner.settings
    assert constant_kwargs["settings"].inertia_type == "constant"
    assert constant_kwargs["settings"].inertia == 0.55


def test_runner_seeds_only_at_run_start(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Construction does not seed global RNG state; run() seeds once before iteration zero."""
    _FakeSwarm.instances.clear()
    seeded: list[int] = []

    def fake_seed(seed: int, change_backend: bool = False) -> None:
        """Record one seeding call."""
        del change_backend
        seeded.append(seed)

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a typed result without running real numerics."""
        del structure, kwargs
        assert seeded == [987]
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "seed_everything", fake_seed)
    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        run={"n_GALLOP_runs": 1, "n_GALLOP_iters": 1, "seed": 987},
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(request)
    assert seeded == []
    runner.run()
    assert seeded == [987]


def test_out_of_memory_error_classification_and_runner_warning(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native CUDA OOM instances and legacy messages are classified and warned distinctly."""
    assert is_out_of_memory_error(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert is_out_of_memory_error(RuntimeError("CUDA out of memory"))
    assert not is_out_of_memory_error(RuntimeError("unexpected failure"))
    _FakeSwarm.instances.clear()

    def failing_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Raise a native CUDA out-of-memory error during the first iteration."""
        del structure, external, internal, kwargs
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate")

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", failing_minimise)
    reporter = _RecordingReporter()
    runner = Runner(
        _request(data_dir, pso={"swarm_size": 4, "n_swarms": 1}),
        reporter=reporter,
    )
    with pytest.raises(torch.cuda.OutOfMemoryError):
        runner.run()
    assert any("GPU out of memory" in message for message in reporter.warnings)


def test_runner_passes_local_progress_callback_to_minimise(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reporter's local-progress hook is wired into single-device minimisation."""
    _FakeSwarm.instances.clear()
    reporter = _RecordingReporter()

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Invoke the supplied progress callback once and return a typed result."""
        del structure
        callback = kwargs["progress_callback"]
        assert callable(callback)
        callback(1, 1, 0.5)
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    runner = Runner(
        _request(data_dir, pso={"swarm_size": 4, "n_swarms": 1}),
        reporter=reporter,
    )
    runner.run()
    assert reporter.local_progress_updates == [(1, 1, 0.5)]


def test_runner_accepts_minimal_reporter_without_optional_hooks(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reporter with only progress and warn hooks completes search and minimise calls."""
    _FakeSwarm.instances.clear()

    def fake_find_lr(
        structure: Any, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Invoke the local progress callback and return a fixed search result."""
        del structure
        kwargs["progress_callback"](1, 1, 0.5)
        return runner_module.local_optimiser.LearningRateSweep(
            np.array([-2.0, -1.0]), np.array([4.0, 2.0]), 0.75, 0.01
        )

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Invoke the local progress callback and return a typed result."""
        del structure
        kwargs["progress_callback"](1, 1, 0.25)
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
    reporter = _MinimalReporter()
    assert isinstance(reporter, runner_module.Reporter)
    runner = Runner(
        _request(
            data_dir,
            optimiser={"find_lr": True, "find_lr_auto_mult": True},
            pso={
                "swarm_size": 4,
                "n_swarms": 1,
                "particle_count_mode": "manual",
            },
        ),
        reporter=reporter,
    )
    result = runner.run()
    assert isinstance(result, RunResult)
    assert runner.learning_rate == pytest.approx(0.01)
    assert len(reporter.updates) == 2
    assert reporter.warnings == []


def test_runner_randomise_worst_zero_percentage_is_a_noop(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero randomise percentage leaves particle scores and velocities untouched."""
    _FakeSwarm.instances.clear()

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a typed result without altering swarm state."""
        del structure, external, internal, kwargs
        return RunResult(
            external=np.zeros((4, 1), dtype=np.float32),
            internal=np.zeros((4, 1), dtype=np.float32),
            chisqd=np.ones(4, dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        run={"n_GALLOP_iters": 1},
        pso={
            "swarm_size": 4,
            "n_swarms": 1,
            "randomise_worst": True,
            "randomise_freq": 1,
            "randomise_percentage": 0.0,
        },
    )
    runner = Runner(request)
    runner.run()
    swarm = _FakeSwarm.instances[-1]
    assert np.all(np.isfinite(swarm.best_chisqd))
    assert np.all(swarm.velocity == 1)


def test_runner_randomise_worst_selects_only_worst_percentage(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A positive percentage randomises exactly the worst particle fraction."""
    _FakeSwarm.instances.clear()

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a typed result without altering swarm state."""
        del structure, external, internal, kwargs
        return RunResult(
            external=np.zeros((4, 1), dtype=np.float32),
            internal=np.zeros((4, 1), dtype=np.float32),
            chisqd=np.ones(4, dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        run={"n_GALLOP_iters": 1},
        pso={
            "swarm_size": 4,
            "n_swarms": 1,
            "randomise_worst": True,
            "randomise_freq": 1,
            "randomise_percentage": 25.0,
        },
    )
    runner = Runner(request)
    runner.run()
    swarm = _FakeSwarm.instances[-1]
    assert np.isfinite(swarm.best_chisqd[:3]).all()
    assert np.isinf(swarm.best_chisqd[3])
    assert swarm.velocity[:3].tolist() == [[1.0], [1.0], [1.0]]
    assert swarm.velocity[3].tolist() == [0.0]


def test_runner_rejects_zero_first_particle_split_for_learning_rate(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero-particle first GPU split cannot run a multi-GPU learning-rate search."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    called: list[bool] = []

    def fail_find_lr(*args: Any, **kwargs: Any) -> Any:
        """Fail if the search is attempted with no particles."""
        del args, kwargs
        called.append(True)
        raise AssertionError("learning-rate search should not be called")

    monkeypatch.setattr(
        runner_module.local_optimiser, "find_learning_rate", fail_find_lr
    )
    settings = _settings(
        run={
            "device": "multi",
            "particle_division": [[0, 50.0], [1, 50.0]],
        },
        optimiser={"find_lr": True, "find_lr_auto_mult": True},
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
        )
    )
    assert runner.use_multi_gpu is True
    runner.settings = replace(runner.settings, particle_division=((0, 0.0), (1, 100.0)))
    with pytest.raises(ValueError, match="positive particle percentage"):
        runner._find_learning_rate(np.zeros((4, 1)), np.zeros((4, 1)))
    assert called == []


def test_runner_refreshes_metadata_when_fused_kernels_self_disable_mid_run(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabled fused geometry, intensity and restraint tiers report exact fallbacks."""
    _FakeSwarm.instances.clear()
    monkeypatch.setattr(runner_module, "triton_available", lambda: True)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    backend_state.reset_backend_state()

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Disable fused core tiers mid-run and return a typed result."""
        del structure, kwargs
        backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
        backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
        backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS)
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    request = _request(
        data_dir,
        run={"device": "cuda:0"},
        optimiser={
            "restraints": [
                DistanceRestraint(atom1="S2", atom2="C3", value=2.0, weight=0.5)
            ]
        },
        backend={"backend": "auto", "allow_compile": False},
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(request)
    assert runner.metadata["geometry_backend"] == "fused"
    assert runner.metadata["intensities_backend"] == "fused"
    assert "fallback_note" not in runner.metadata
    result = runner.run()
    expected_note = FALLBACK_NOTE_SEPARATOR.join(
        [
            GEOMETRY_FUSED_FALLBACK_NOTE,
            intensity_fused_fallback_note(Backend.REFERENCE),
            RESTRAINTS_FUSED_FALLBACK_NOTE,
        ]
    )
    assert result.metadata["geometry_backend"] == "reference"
    assert result.metadata["intensities_backend"] == "reference"
    assert result.metadata["resolved_backend"] == "reference"
    assert result.metadata["fused_disabled"] is True
    assert result.metadata["fallback_note"] == expected_note
    assert result.metadata["restraints_fused_disabled"] is True
    assert runner.metadata["intensities_backend"] == "reference"
    assert runner.metadata["fallback_note"] == expected_note


@pytest.mark.parametrize(
    (
        "flag_domain",
        "with_restraint",
        "expected_resolved",
        "expected_note",
        "expected_flag",
    ),
    [
        (
            BackendDomain.GEOMETRY,
            False,
            "reference+fused",
            GEOMETRY_FUSED_FALLBACK_NOTE,
            "geometry_fused_disabled",
        ),
        (
            BackendDomain.INTENSITIES,
            False,
            "fused+reference",
            intensity_fused_fallback_note(Backend.REFERENCE),
            "intensities_fused_disabled",
        ),
        (
            BackendDomain.RESTRAINTS,
            True,
            "fused",
            RESTRAINTS_FUSED_FALLBACK_NOTE,
            "restraints_fused_disabled",
        ),
    ],
)
def test_runner_partial_fused_disable_stays_scoped_across_iterations(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag_domain: BackendDomain,
    with_restraint: bool,
    expected_resolved: str,
    expected_note: str,
    expected_flag: str,
) -> None:
    """A single disabled fused stage never invents fallbacks for the other stages."""
    _FakeSwarm.instances.clear()
    precise_flags = (
        "geometry_fused_disabled",
        "intensities_fused_disabled",
        "restraints_fused_disabled",
    )
    monkeypatch.setattr(runner_module, "triton_available", lambda: True)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    backend_state.reset_backend_state()

    def fake_minimise(
        structure: Any,
        *,
        external: np.ndarray,
        internal: np.ndarray,
        run: int,
        **kwargs: Any,
    ) -> RunResult:
        """Disable one fused stage on the first iteration and return typed results."""
        del structure, kwargs
        if run == 0:
            backend_state.mark_fused_disabled(flag_domain)
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=run,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    optimiser: dict[str, Any] = {}
    if with_restraint:
        optimiser["restraints"] = [
            DistanceRestraint(atom1="S2", atom2="C3", value=2.0, weight=0.5)
        ]
    request = _request(
        data_dir,
        run={"n_GALLOP_iters": 2, "device": "cuda:0"},
        optimiser=optimiser,
        backend={"backend": "auto", "allow_compile": False},
        pso={"swarm_size": 4, "n_swarms": 1},
    )
    runner = Runner(request)
    assert runner.metadata["resolved_backend"] == "fused"
    assert "fallback_note" not in runner.metadata
    runner.run()
    assert len(runner.results[0]) == 2
    for result in runner.results[0]:
        metadata = result.metadata
        assert metadata["resolved_backend"] == expected_resolved
        assert metadata[expected_flag] is True
        assert metadata["fallback_note"] == expected_note
        for other_flag in precise_flags:
            if other_flag != expected_flag:
                assert other_flag not in metadata
    assert runner.metadata["resolved_backend"] == expected_resolved
    assert runner.metadata["fallback_note"] == expected_note


def test_runner_records_pre_disabled_geometry_metadata(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A geometry tier disabled before Runner construction still reports its fallback."""
    _FakeSwarm.instances.clear()
    monkeypatch.setattr(runner_module, "triton_available", lambda: True)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    backend_state.reset_backend_state()
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a typed result without changing disable flags."""
        del structure, kwargs
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    runner = Runner(
        _request(
            data_dir,
            run={"device": "cuda:0"},
            backend={"backend": "auto", "allow_compile": False},
            pso={"swarm_size": 4, "n_swarms": 1},
        )
    )
    assert runner.metadata["geometry_backend"] == "reference"
    assert runner.metadata["intensities_backend"] == "fused"
    assert runner.metadata["resolved_backend"] == "reference+fused"
    assert runner.metadata["geometry_fused_disabled"] is True
    assert "intensities_fused_disabled" not in runner.metadata
    assert runner.metadata["fallback_note"] == GEOMETRY_FUSED_FALLBACK_NOTE
    result = runner.run()
    assert result.metadata["resolved_backend"] == "reference+fused"
    assert result.metadata["fallback_note"] == GEOMETRY_FUSED_FALLBACK_NOTE


def test_runner_restraint_fused_disable_without_restraints_omits_note(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restraint disable flag without any restraints carries no restraint fallback note."""
    _FakeSwarm.instances.clear()
    monkeypatch.setattr(runner_module, "triton_available", lambda: True)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    backend_state.reset_backend_state()
    backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS)

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Return a typed result without changing disable flags."""
        del structure, kwargs
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=0,
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    runner = Runner(
        _request(
            data_dir,
            run={"device": "cuda:0"},
            backend={"backend": "auto", "allow_compile": False},
            pso={"swarm_size": 4, "n_swarms": 1},
        )
    )
    assert runner.metadata["resolved_backend"] == "fused"
    assert runner.metadata["restraints_fused_disabled"] is True
    assert "fallback_note" not in runner.metadata
    result = runner.run()
    assert result.metadata["resolved_backend"] == "fused"
    assert "fallback_note" not in result.metadata


def test_runner_reflects_multigpu_worker_fallback_metadata(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata reported by a multi-GPU worker updates the parent result and runner."""
    _FakeSwarm.instances.clear()
    monkeypatch.setattr(runner_module, "triton_available", lambda: True)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    class _FakePool:
        """Pool stub implementing the lifecycle used by Runner."""

        def close(self) -> None:
            """Mark the pool closed."""
            pass

        def join(self) -> None:
            """Mark the pool joined."""
            pass

    class _FakeContext:
        """Spawn context stub returning the fake pool."""

        def Pool(self, processes: int) -> _FakePool:
            """Ignore the process count and return a fake pool."""
            del processes
            return _FakePool()

    worker_note = (
        "fused geometry fallback: the fused ZM->Cart kernels were disabled after "
        "a failure; geometry fell back to the reference implementation"
    )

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
        dw_annealing_boost: float = 0.0,
        dw_annealing_final_boost: float = 0.0,
    ) -> RunResult:
        """Return a result carrying worker fallback metadata."""
        del (
            self,
            structure,
            settings,
            pool,
            start_time,
            dw_annealing_boost,
            dw_annealing_final_boost,
        )
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=iteration,
            metadata={
                "geometry_backend": "reference",
                "intensities_backend": "reference",
                "resolved_backend": "reference",
                "geometry_fused_disabled": True,
                "compile_disabled": True,
                "fallback_note": worker_note,
            },
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.mp, "get_context", lambda _method: _FakeContext())
    monkeypatch.setattr(runner_module.MultiGpuBackend, "minimise", fake_dispatch)
    settings = _settings(
        run={
            "device": "multi",
            "particle_division": [[0, 50.0], [1, 50.0]],
        },
        backend={
            "backend": "auto",
            "intensities_backend": "compile",
            "allow_compile": True,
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
        )
    )
    assert runner.metadata["geometry_backend"] == "fused"
    assert runner.metadata["intensities_backend"] == "compile"
    result = runner.run()
    assert result.metadata["geometry_backend"] == "reference"
    assert result.metadata["intensities_backend"] == "reference"
    assert result.metadata["resolved_backend"] == "reference"
    assert result.metadata["fused_disabled"] is True
    assert result.metadata["compile_disabled"] is True
    assert result.metadata["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [GEOMETRY_FUSED_FALLBACK_NOTE, COMPILE_FALLBACK_NOTE]
    )
    assert runner.metadata["geometry_backend"] == "reference"


def test_runner_dw_annealing_schedule_resets_per_run_and_lr_uses_start_sigma(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DW annealing sigmas follow each independent run's outer iterations and LR uses start sigma."""
    _FakeSwarm.instances.clear()
    captured_minimise: list[float] = []
    captured_final: list[float] = []
    captured_find_lr: dict[str, Any] = {}

    def fake_find_lr(structure: Any, **kwargs: Any) -> Any:
        """Capture the learning-rate search boost and return a fixed sweep."""
        del structure
        captured_find_lr.update(kwargs)
        return runner_module.local_optimiser.LearningRateSweep(
            np.array([0.01, 0.02]),
            np.array([5.0, 2.0]),
            0.75,
            0.015,
        )

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Capture each outer iteration boost and return a typed result."""
        del structure
        captured_minimise.append(float(kwargs["dw_annealing_boost"]))
        captured_final.append(float(kwargs["dw_annealing_final_boost"]))
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=int(kwargs["run"]),
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(
        runner_module.local_optimiser, "find_learning_rate", fake_find_lr
    )
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    settings = _settings(
        run={"n_GALLOP_runs": 2, "n_GALLOP_iters": 3, "device": "cpu", "seed": 123},
        calculation={
            "dw_annealing_enabled": True,
            "dw_annealing_schedule": "cosine",
            "dw_annealing_start_sigma": 0.5,
            "dw_annealing_end_sigma": 0.0,
        },
        optimiser={
            "find_lr": True,
            "find_lr_auto_mult": True,
            "n_LO_iters": 1,
            "n_cooldown": 1,
            "learning_rate_schedule": "constant",
            "lr": 0.01,
        },
        pso={
            "swarm_size": 4,
            "n_swarms": 1,
            "particle_count_mode": "manual",
        },
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
        )
    )
    runner.run()
    assert captured_find_lr["dw_annealing_boost"] == pytest.approx(
        dw_boost_from_sigma(0.5)
    )
    assert "dw_annealing_final_boost" not in captured_find_lr
    assert captured_minimise == pytest.approx(
        [
            dw_boost_from_sigma(0.5),
            dw_boost_from_sigma(0.25),
            0.0,
            dw_boost_from_sigma(0.5),
            dw_boost_from_sigma(0.25),
            0.0,
        ]
    )
    assert captured_final == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    first_run_sigmas = [
        result.metadata["dw_annealing"]["sigma"] for result in runner.results[0]
    ]
    assert first_run_sigmas == pytest.approx([0.5, 0.25, 0.0])
    first_run_boosts = [
        result.metadata["dw_annealing"]["boost"] for result in runner.results[0]
    ]
    assert first_run_boosts == pytest.approx(
        [dw_boost_from_sigma(0.5), dw_boost_from_sigma(0.25), 0.0]
    )
    for run_index, run_results in enumerate(runner.results):
        for iteration, result in enumerate(run_results):
            state = result.metadata["dw_annealing"]
            assert state["enabled"] is True
            assert state["active"] is True
            assert state["schedule"] == "cosine"
            assert state["start_sigma"] == pytest.approx(0.5)
            assert state["end_sigma"] == pytest.approx(0.0)
            assert state["final_sigma"] == pytest.approx(0.0)
            assert state["final_boost"] == pytest.approx(0.0)
            assert state["run_index"] == run_index
            assert state["iteration"] == iteration
            assert state["n_iterations"] == 3
            assert result.metadata["dw_annealing_sigma"] == pytest.approx(
                state["sigma"]
            )
            assert result.metadata["dw_annealing_final_sigma"] == pytest.approx(
                state["final_sigma"]
            )
            assert result.metadata["dw_annealing_boost"] == pytest.approx(
                state["boost"]
            )
            assert result.metadata["dw_annealing_final_boost"] == pytest.approx(
                state["final_boost"]
            )
    assert runner.metadata["dw_annealing"]["sigma"] == pytest.approx(0.0)
    assert runner.metadata["dw_annealing"]["boost"] == pytest.approx(0.0)
    assert runner.metadata["dw_annealing"]["iteration"] == 2


def test_runner_dw_annealing_is_noop_without_dw_factors(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Enabling annealing while DW factors are excluded logs a no-op and sends zero boost."""
    _FakeSwarm.instances.clear()
    captured: list[float] = []
    captured_final: list[float] = []

    def fake_minimise(
        structure: Any, *, external: np.ndarray, internal: np.ndarray, **kwargs: Any
    ) -> RunResult:
        """Capture the effective boost passed to local minimisation."""
        del structure
        captured.append(float(kwargs["dw_annealing_boost"]))
        captured_final.append(float(kwargs["dw_annealing_final_boost"]))
        return RunResult(
            external=np.asarray(external),
            internal=np.asarray(internal),
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=int(kwargs["run"]),
        )

    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    settings = _settings(
        run={"n_GALLOP_runs": 1, "n_GALLOP_iters": 2, "device": "cpu", "seed": 123},
        calculation={
            "include_dw_factors": False,
            "dw_annealing_enabled": True,
            "dw_annealing_start_sigma": 0.5,
            "dw_annealing_end_sigma": 0.0,
        },
        pso={
            "swarm_size": 4,
            "n_swarms": 1,
            "particle_count_mode": "manual",
        },
    )
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
        )
    )
    with caplog.at_level("WARNING", logger="gallop.api.runner"):
        result = runner.run()
    assert captured == pytest.approx([0.0, 0.0])
    assert captured_final == pytest.approx([0.0, 0.0])
    state = result.metadata["dw_annealing"]
    assert state["enabled"] is True
    assert state["active"] is False
    assert state["sigma"] == pytest.approx(0.0)
    assert state["boost"] == pytest.approx(0.0)
    assert state["final_sigma"] == pytest.approx(0.0)
    assert state["final_boost"] == pytest.approx(0.0)
    assert state["inactive_reason"] == "include_dw_factors_disabled"
    assert result.metadata["dw_annealing_sigma"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_boost"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_final_sigma"] == pytest.approx(0.0)
    assert result.metadata["dw_annealing_final_boost"] == pytest.approx(0.0)
    assert "no-op" in caplog.text
