"""Run-preparation tuning integration, provenance and reproducibility tests."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import particle_tuning as particle_tuning_module
from gallop.api import run_tuning as run_tuning_module
from gallop.api import runner as runner_module
from gallop.api.results import RunResult
from gallop.api.run_tuning import (
    RunTuningResolution,
    prepare_tuning_for_request,
    resolve_run_tuning,
)
from gallop.api.runner import Runner
from gallop.config import RunRequest, RunSettings
from gallop.core.backends.triton_tuning import (
    DEFAULT_SAMPLE_BLOCK_S,
    INTENSITY_BLOCK_SIZE_NAMES,
    TritonBlockSelection,
    intensity_family_name,
)
from gallop.optim.settings import Settings
from gallop.tuning import (
    CandidateMeasurement,
    ParticleTuningResult,
    TritonBlockTuningResult,
    TuningProvenance,
    TuningSource,
)


def _settings(**overrides: Any) -> RunSettings:
    """Build small CPU reference settings for run-tuning tests."""
    base: dict[str, Any] = {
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
        "pso": {
            "n_swarms": 1,
            "swarm_size": 4,
            "particle_count_mode": "manual",
        },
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
    """Build a small Famotidine run request with optional section overrides."""
    return RunRequest(
        data_file=str(data_dir / "Famotidine.sdi"),
        source="DASH",
        zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
        settings=_settings(**overrides),
        save_cif=False,
        save_trajectories=False,
    )


class _RecordingReporter:
    """Reporter capturing phases, warnings and progress updates."""

    def __init__(self) -> None:
        """Create empty phase, warning and update lists."""
        self.phases: list[str] = []
        self.warnings: list[str] = []
        self.updates: list[Any] = []

    def progress(self, update: Any) -> None:
        """Record one progress update."""
        self.updates.append(update)

    def warn(self, message: str) -> None:
        """Record one warning message."""
        self.warnings.append(message)

    def phase(self, name: str) -> None:
        """Record one phase transition."""
        self.phases.append(name)


class _FakeSwarm:
    """Minimal deterministic swarm stub for operational Runner loops."""

    instances: list[_FakeSwarm] = []

    def __init__(
        self,
        crystal: Any,
        settings: Settings,
        n_particles: int | None = None,
        n_swarms: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Store construction arguments and initialise deterministic positions."""
        del n_swarms, kwargs
        self.crystal = crystal
        self.settings = settings
        self.n_particles = int(
            n_particles
            if n_particles is not None
            else settings.n_swarms * settings.swarm_size
        )
        if crystal.total_external_degrees_of_freedom is None:
            crystal.get_total_degrees_of_freedom(verbose=False)
        self.external = np.zeros(
            (self.n_particles, crystal.total_external_degrees_of_freedom),
            dtype=np.float32,
        )
        self.internal = np.zeros(
            (self.n_particles, crystal.total_internal_degrees_of_freedom),
            dtype=np.float32,
        )
        _FakeSwarm.instances.append(self)

    def get_initial_positions(self, mdb: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic initial particle positions."""
        del mdb
        return self.external.copy(), self.internal.copy()

    def update_position(
        self, result: RunResult, verbose: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return shifted positions for the next swarm iteration."""
        del verbose
        external = np.asarray(result.external) + 1.0
        internal = np.asarray(result.internal) + 0.5
        self.external = external
        self.internal = internal
        return external, internal


def _particle_result(
    *,
    source: TuningSource,
    selected_particles: int = 1000,
    selected_swarm_size: int = 100,
    n_swarms: int = 10,
    fallback_reason: str | None = None,
    measurements: tuple[CandidateMeasurement, ...] | None = None,
    selected_measurement: CandidateMeasurement | None = None,
    predicted_iteration_seconds: float | None = 1.5,
    predicted_throughput: float | None = None,
    stop_reason: str | None = "completed",
    probe_elapsed_seconds: float | None = 0.5,
    probe_triton_block_s: int | None = None,
    probe_intensity_blocks: tuple[int, int, int, int] | None = None,
    probe_fast_trig: bool | None = None,
) -> ParticleTuningResult:
    """Build a synthetic particle tuning result with provenance and optional measurements."""
    candidate_measurement = (
        selected_measurement
        if selected_measurement is not None
        else CandidateMeasurement(
            candidate=selected_particles,
            throughput=2000.0,
            step_time_seconds=0.25,
            predicted_iteration_seconds=1.5,
            peak_memory_bytes=4096,
        )
    )
    if predicted_throughput is None:
        predicted_throughput = (
            candidate_measurement.throughput
            if candidate_measurement.succeeded
            else None
        )
    return ParticleTuningResult(
        selected_particles=selected_particles,
        provenance=TuningProvenance(
            source=source,
            cache_key="a" * 64,
            cache_age_seconds=12.0 if source is TuningSource.CACHE else None,
            fallback_reason=fallback_reason,
            requested_mode="auto_throughput",
        ),
        selected_measurement=candidate_measurement,
        measurements=(
            (candidate_measurement,) if measurements is None else measurements
        ),
        predicted_iteration_seconds=predicted_iteration_seconds,
        predicted_throughput=predicted_throughput,
        peak_memory_bytes=4096,
        n_swarms=n_swarms,
        selected_swarm_size=selected_swarm_size,
        stop_reason=stop_reason,
        probe_elapsed_seconds=probe_elapsed_seconds,
        probe_triton_block_s=probe_triton_block_s,
        probe_intensity_blocks=probe_intensity_blocks,
        probe_fast_trig=probe_fast_trig,
    )


def _triton_selection(
    *,
    block_s: int = 64,
    intensity_blocks: tuple[int, int, int, int] = (32, 8, 64, 4),
    fast_trig: bool = False,
    source: TuningSource = TuningSource.PROBE,
    fallback_reason: str | None = None,
) -> TritonBlockSelection:
    """Build a synthetic resolved Triton selection with per-family results."""
    measurement = CandidateMeasurement(
        candidate=block_s,
        throughput=12.5,
        step_time_seconds=0.08,
        predicted_iteration_seconds=0.8,
        peak_memory_bytes=2048,
    )
    provenance = TuningProvenance(
        source=source,
        cache_key="b" * 64,
        cache_age_seconds=5.0 if source is TuningSource.CACHE else None,
        fallback_reason=fallback_reason,
        requested_mode="auto",
    )
    sample_result = TritonBlockTuningResult(
        block_sizes={"triton_block_s": block_s},
        provenance=provenance,
        kernel="sample_block",
        selected_candidate=block_s if source is not TuningSource.FALLBACK else None,
        selected_measurement=(
            measurement if source is not TuningSource.FALLBACK else None
        ),
        measurements=(measurement,),
        predicted_step_seconds=0.08,
        predicted_iteration_seconds=0.8,
        predicted_throughput=12.5,
    )
    intensity_family = intensity_family_name(fast_trig)
    intensity_result = TritonBlockTuningResult(
        block_sizes=dict(
            zip(INTENSITY_BLOCK_SIZE_NAMES, intensity_blocks, strict=True)
        ),
        provenance=provenance,
        kernel=intensity_family,
        selected_candidate=1 if source is not TuningSource.FALLBACK else None,
        selected_measurement=(
            measurement if source is not TuningSource.FALLBACK else None
        ),
        measurements=(measurement,),
        predicted_step_seconds=0.08,
        predicted_iteration_seconds=0.8,
        predicted_throughput=12.5,
    )
    return TritonBlockSelection(
        triton_block_s=block_s,
        intensity_blocks=intensity_blocks,
        fast_trig=fast_trig,
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
        results={
            "sample_block": sample_result,
            intensity_family: intensity_result,
        },
        sample_block_result=sample_result,
        intensity_result=intensity_result,
    )


def _strict_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Round-trip a metadata payload through strict JSON and return it."""
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert isinstance(decoded, dict)
    return decoded


def _rng_state() -> tuple[Any, Any, torch.Tensor]:
    """Capture Python, NumPy and PyTorch CPU random state."""
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def _assert_rng_state_equal(
    before: tuple[Any, Any, torch.Tensor],
    after: tuple[Any, Any, torch.Tensor],
) -> None:
    """Assert captured Python, NumPy and PyTorch random states are identical."""
    assert before[0] == after[0]
    assert before[1][0] == after[1][0]
    assert np.array_equal(before[1][1], after[1][1])
    assert before[1][2:] == after[1][2:]
    assert torch.equal(before[2], after[2])


def _allow_triton_probe(**kwargs: Any) -> None:
    """Return no unavailable reason so tests can exercise the active probe path."""
    del kwargs
    return None


def _install_fake_swarm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the operational Runner swarm with the deterministic stub."""
    _FakeSwarm.instances.clear()
    monkeypatch.setattr(runner_module, "Swarm", _FakeSwarm)


def test_manual_modes_skip_tuners_and_preserve_settings(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manual/default modes do not call tuners, cache or phases and keep settings identical."""
    reporter = _RecordingReporter()

    def fail_tuner(*args: Any, **kwargs: Any) -> Any:
        """Fail if any tuning or probe path is invoked in manual/default mode."""
        del args, kwargs
        raise AssertionError("manual/default modes must not probe or tune")

    monkeypatch.setattr(run_tuning_module, "tune_particle_count", fail_tuner)
    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fail_tuner)
    monkeypatch.setattr(run_tuning_module, "Swarm", fail_tuner)
    cache_dir = tmp_path / "unused-cache"
    runner = Runner(
        _request(data_dir),
        reporter=reporter,
        tuning_cache_dir=cache_dir,
    )
    base_settings = runner.settings
    resolution = runner.prepare_tuning()
    assert runner.prepare_tuning() is resolution
    assert resolution.tuning_performed is False
    assert resolution.particle_source is TuningSource.MANUAL
    assert resolution.resolved_particles == 4
    assert resolution.resolved_n_swarms == 1
    assert resolution.resolved_swarm_size == 4
    assert resolution.triton_selection.triton_block_s == base_settings.triton_block_s
    assert (
        resolution.triton_selection.sample_block_result.provenance.source
        is TuningSource.MANUAL
    )
    assert (
        resolution.triton_selection.intensity_result.provenance.source
        is TuningSource.DEFAULT
    )
    assert resolution.use_resolved_intensity_options is False
    assert runner.settings is base_settings
    assert reporter.phases == []
    assert reporter.warnings == []
    assert not cache_dir.exists()
    payload = _strict_json(resolution.to_dict())
    assert payload == resolution.to_dict()
    assert payload["requested_modes"] == {
        "particle_count_mode": "manual",
        "triton_block_mode": "manual",
        "intensity_triton_blocks": "default",
    }
    assert payload["cache_dir_present"] is True
    assert payload["cache_dir"] == str(cache_dir)
    assert payload["tuning_performed"] is False
    particle = payload["particle"]
    assert isinstance(particle, dict)
    assert particle["source"] == "manual"
    assert particle["n_swarms"] == 1
    assert particle["swarm_size"] == 4
    assert particle["total_particles"] == 4
    assert "requested_n_swarms" not in particle
    assert "requested_particles" not in particle
    assert "selected_n_swarms" not in particle
    assert particle["predicted_iteration_scope"] == "local_optimisation_phase"
    assert particle["probe_triton"] is None
    assert particle["run_triton"]["triton_block_s"] == base_settings.triton_block_s
    assert particle["triton_config_matches_run"] is None
    triton = payload["triton"]
    assert isinstance(triton, dict)
    assert triton["triton_block_s"] == base_settings.triton_block_s
    assert triton["requested_modes"] == {
        "triton_block_mode": "manual",
        "intensity_triton_blocks": "default",
    }
    assert runner.metadata["tuning"] == payload


def test_default_triton_modes_are_auto_and_fallback_on_cpu(
    data_dir: Path,
) -> None:
    """Default settings select Triton Auto and report tested-default fallback on CPU."""
    reporter = _RecordingReporter()
    settings = RunSettings(
        run={"n_GALLOP_iters": 1, "device": "cpu", "seed": 123},
        structure={"ignore_H_atoms": True},
        optimiser={
            "find_lr": False,
            "n_LO_iters": 1,
            "n_cooldown": 1,
            "learning_rate_schedule": "constant",
            "lr": 0.01,
        },
        pso={"n_swarms": 1, "swarm_size": 4, "particle_count_mode": "manual"},
        backend={"backend": "reference", "allow_compile": False},
    )
    assert settings.backend.triton_block_mode == "auto"
    assert settings.backend.intensity_triton_blocks == "auto"
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=settings,
            save_cif=False,
            save_trajectories=False,
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.triton_block_mode == "auto"
    assert resolution.intensity_triton_blocks == "auto"
    assert resolution.tuning_performed is True
    assert resolution.triton_selection.triton_block_s == DEFAULT_SAMPLE_BLOCK_S
    assert (
        resolution.triton_selection.sample_block_result.provenance.source
        is TuningSource.FALLBACK
    )
    assert resolution.triton_selection.intensity_result is not None
    assert (
        resolution.triton_selection.intensity_result.provenance.source
        is TuningSource.FALLBACK
    )
    assert runner.settings.triton_block_s == DEFAULT_SAMPLE_BLOCK_S
    payload = _strict_json(resolution.to_dict())
    assert payload["requested_modes"]["triton_block_mode"] == "auto"
    assert payload["requested_modes"]["intensity_triton_blocks"] == "auto"
    assert any(
        "CUDA kernel block auto-tuning fell back to tested defaults" in warning
        for warning in reporter.warnings
    )


def test_particle_auto_applies_resolved_population_and_provenance(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto particle tuning resolves swarms with fixed swarm_size and records provenance."""
    reporter = _RecordingReporter()
    tune_calls: list[dict[str, Any]] = []
    failed = CandidateMeasurement.failed(1000, "out of memory: simulated")
    selected = CandidateMeasurement(
        candidate=2000,
        throughput=2500.0,
        step_time_seconds=0.4,
        predicted_iteration_seconds=2.0,
        peak_memory_bytes=8192,
    )
    result = _particle_result(
        source=TuningSource.PROBE,
        selected_particles=2000,
        selected_swarm_size=100,
        n_swarms=20,
        selected_measurement=selected,
        measurements=(failed, selected),
    )

    def fake_tune(
        structure_arg: Any, settings_arg: Settings, **kwargs: Any
    ) -> ParticleTuningResult:
        """Record particle tuning arguments and return a fixed selected population."""
        tune_calls.append(
            {
                "structure": structure_arg,
                "settings": settings_arg,
                **kwargs,
            }
        )
        return result

    monkeypatch.setattr(run_tuning_module, "tune_particle_count", fake_tune)
    runner = Runner(
        _request(
            data_dir,
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
            },
        ),
        reporter=reporter,
        tuning_cache_dir=tmp_path,
    )
    resolution = runner.prepare_tuning()
    assert len(tune_calls) == 1
    call = tune_calls[0]
    assert call["structure"] is runner.structure
    assert call["settings"] is runner._base_settings
    assert call["cache_dir"] == tmp_path
    assert call["requested_n_swarms"] == 10
    assert call["device"] == torch.device("cpu")
    assert call["dtype"] is torch.float32
    assert call["n_reflections"] == runner.n_reflections
    assert call["profile"] is runner.request.profile
    assert call["step"] == runner.request.step
    assert call["learning_rate"] == pytest.approx(runner._base_settings.lr)
    assert call["force_refresh"] is False
    assert resolution.resolved_particles == 2000
    assert resolution.resolved_n_swarms == 20
    assert resolution.resolved_swarm_size == 100
    assert resolution.particle_source is TuningSource.PROBE
    assert runner.settings.swarm_size == 100
    assert runner.settings.n_swarms == 20
    assert runner.request.settings.pso.swarm_size == 100
    assert runner.request.settings.pso.n_swarms == 10
    assert reporter.phases == ["tuning"]
    assert reporter.warnings == []
    payload = _strict_json(resolution.to_dict())
    assert runner.metadata["tuning"] == payload
    particle = payload["particle"]
    assert isinstance(particle, dict)
    assert particle["n_swarms"] == 20
    assert particle["swarm_size"] == 100
    assert particle["total_particles"] == 2000
    assert "requested_n_swarms" not in particle
    assert "requested_particles" not in particle
    assert "selected_n_swarms" not in particle
    assert particle["source"] == "probe"
    assert particle["cache_key"] == "a" * 64
    assert particle["fallback_reason"] is None
    assert particle["predicted_iteration_scope"] == "local_optimisation_phase"
    assert particle["predicted_iteration_seconds"] == pytest.approx(1.5)
    assert particle["predicted_throughput"] == pytest.approx(2500.0)
    assert particle["peak_memory_bytes"] == 4096
    assert particle["stop_reason"] == "completed"
    assert particle["probe_elapsed_seconds"] == pytest.approx(0.5)
    assert particle["probe_triton"] is None
    assert particle["run_triton"]["triton_block_s"] == DEFAULT_SAMPLE_BLOCK_S
    assert particle["triton_config_matches_run"] is None
    assert particle["selected_measurement"]["candidate"] == 2000
    measurements = particle["measurements"]
    assert measurements["count"] == 2
    assert measurements["succeeded"] == 1
    assert measurements["failed"] == 1
    assert {item["candidate"] for item in measurements["candidates"]} == {1000, 2000}
    assert payload["cache_dir_present"] is True
    assert payload["cache_dir"] == str(tmp_path)

    assert runner.prepare_tuning() is resolution
    assert len(tune_calls) == 1
    refreshed = runner.prepare_tuning(force_refresh=True)
    assert len(tune_calls) == 2
    assert tune_calls[1]["force_refresh"] is True
    assert refreshed.resolved_n_swarms == 20
    assert refreshed.resolved_swarm_size == 100


def test_particle_auto_fallback_keeps_configured_population_and_warns(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Particle tuning fallback retains configured settings and emits a warning and provenance."""
    reporter = _RecordingReporter()
    failed = CandidateMeasurement.failed(1000, "out of memory: simulated")
    result = _particle_result(
        source=TuningSource.FALLBACK,
        selected_particles=1000,
        selected_swarm_size=100,
        fallback_reason="probe produced no usable candidate",
        measurements=(failed,),
        selected_measurement=failed,
    )

    def fake_tune(
        structure_arg: Any, settings_arg: Settings, **kwargs: Any
    ) -> ParticleTuningResult:
        """Return a fallback particle tuning result."""
        del structure_arg, settings_arg, kwargs
        return result

    monkeypatch.setattr(run_tuning_module, "tune_particle_count", fake_tune)
    runner = Runner(
        _request(
            data_dir,
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
            },
        ),
        reporter=reporter,
    )
    base_settings = runner._base_settings
    resolution = runner.prepare_tuning()
    assert resolution.particle_source is TuningSource.FALLBACK
    assert resolution.resolved_particles == 1000
    assert resolution.resolved_n_swarms == 10
    assert resolution.resolved_swarm_size == 100
    assert runner.settings is base_settings
    assert runner.settings.swarm_size == 100
    assert reporter.phases == ["tuning"]
    assert len(reporter.warnings) == 1
    assert "Particle-count auto-tuning fell back" in reporter.warnings[0]
    assert "probe produced no usable candidate" in reporter.warnings[0]
    payload = _strict_json(resolution.to_dict())
    particle = payload["particle"]
    assert isinstance(particle, dict)
    assert particle["source"] == "fallback"
    assert particle["fallback_reason"] == "probe produced no usable candidate"
    assert particle["n_swarms"] == 10
    assert particle["swarm_size"] == 100
    assert particle["total_particles"] == 1000
    assert "requested_n_swarms" not in particle
    assert "requested_particles" not in particle
    assert "selected_n_swarms" not in particle
    assert particle["measurements"]["failed"] == 1


def test_particle_auto_capped_fallback_applies_bounded_population(
    data_dir: Path,
) -> None:
    """A positive particle cap bounds the executed fallback population and warns."""
    reporter = _RecordingReporter()
    runner = Runner(
        _request(
            data_dir,
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
                "auto_max_particles": 400,
            },
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.particle_source is TuningSource.FALLBACK
    assert resolution.resolved_n_swarms == 4
    assert resolution.resolved_swarm_size == 100
    assert resolution.resolved_particles == 400
    assert runner.settings.n_swarms == 4
    assert runner.settings.swarm_size == 100
    assert any(
        "cap-bounded population" in warning and "clamped" in warning
        for warning in reporter.warnings
    )
    payload = _strict_json(resolution.to_dict())
    particle = payload["particle"]
    assert isinstance(particle, dict)
    assert particle["n_swarms"] == 4
    assert particle["total_particles"] == 400
    assert "clamped" in str(particle["fallback_reason"])


def test_capped_particle_fallback_population_prepares_triton_inputs(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cap-clamped fallback population feeds Triton preparation, not configured counts."""
    reporter = _RecordingReporter()
    selection = _triton_selection(
        block_s=64,
        source=TuningSource.FALLBACK,
        fallback_reason="test fallback",
    )
    resolve_calls: list[dict[str, Any]] = []

    def fake_resolve_triton(inputs: Any, **kwargs: Any) -> TritonBlockSelection:
        """Record prepared Triton inputs and return a fixed selection."""
        resolve_calls.append({"inputs": inputs, **kwargs})
        return selection

    monkeypatch.setattr(
        run_tuning_module, "_triton_probe_unavailable_reason", _allow_triton_probe
    )
    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fake_resolve_triton)
    runner = Runner(
        _request(
            data_dir,
            run={"device": "cpu"},
            pso={
                "n_swarms": 10,
                "swarm_size": 10,
                "particle_count_mode": "auto_throughput",
                "auto_max_particles": 40,
            },
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
        tuning_cache_dir=tmp_path,
    )
    resolution = runner.prepare_tuning()
    assert resolution.particle_source is TuningSource.FALLBACK
    assert resolution.resolved_n_swarms == 4
    assert resolution.resolved_particles == 40
    assert len(resolve_calls) == 1
    inputs = resolve_calls[0]["inputs"]
    assert inputs.external is not None
    assert inputs.external.shape[0] == resolution.resolved_particles == 40
    assert runner.settings.n_swarms == 4
    assert runner.settings.swarm_size == 10


def test_particle_auto_falls_back_on_cpu_and_multi_gpu_contexts(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Automatic particle tuning falls back to configured counts on CPU and multi-GPU."""
    reporter = _RecordingReporter()

    def fail_probe(*args: Any, **kwargs: Any) -> Any:
        """Fail if unsupported contexts attempt to probe."""
        del args, kwargs
        raise AssertionError("unsupported contexts must not probe")

    monkeypatch.setattr(particle_tuning_module, "probe_particle_throughput", fail_probe)
    cpu_runner = Runner(
        _request(
            data_dir,
            run={"device": "cpu"},
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
            },
        ),
        reporter=reporter,
    )
    cpu_resolution = cpu_runner.prepare_tuning()
    assert cpu_resolution.particle_source is TuningSource.FALLBACK
    assert cpu_resolution.resolved_particles == 1000
    assert cpu_resolution.resolved_n_swarms == 10
    assert cpu_resolution.resolved_swarm_size == 100
    assert "configured population" in reporter.warnings[0]
    assert "single CUDA device" in reporter.warnings[0]
    payload = _strict_json(cpu_resolution.to_dict())
    assert payload["particle"]["source"] == "fallback"
    assert payload["particle"]["n_swarms"] == 10
    assert payload["particle"]["total_particles"] == 1000
    assert payload["particle"]["fallback_reason"]

    reporter_multi = _RecordingReporter()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    multi_runner = Runner(
        _request(
            data_dir,
            run={
                "device": "multi",
                "particle_division": [[0, 50.0], [1, 50.0]],
            },
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
            },
        ),
        reporter=reporter_multi,
    )
    assert multi_runner.use_multi_gpu is True
    multi_resolution = multi_runner.prepare_tuning()
    assert multi_resolution.particle_source is TuningSource.FALLBACK
    assert multi_resolution.resolved_particles == 1000
    assert multi_resolution.resolved_n_swarms == 10
    assert any("multi-GPU" in warning for warning in reporter_multi.warnings)


def test_particle_auto_non_oom_tune_exception_falls_back_with_warning(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected tune exception becomes fallback provenance instead of failing the run."""
    reporter = _RecordingReporter()

    def fail_tune(*args: Any, **kwargs: Any) -> Any:
        """Simulate an unexpected non-OOM tuning failure."""
        del args, kwargs
        raise RuntimeError("CUDA kernel launch failed")

    monkeypatch.setattr(run_tuning_module, "tune_particle_count", fail_tune)
    runner = Runner(
        _request(
            data_dir,
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
            },
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.particle_source is TuningSource.FALLBACK
    assert resolution.resolved_n_swarms == 10
    assert resolution.resolved_swarm_size == 100
    assert runner.settings.swarm_size == 100
    assert any("CUDA kernel launch failed" in warning for warning in reporter.warnings)
    payload = _strict_json(resolution.to_dict())
    assert payload["particle"]["source"] == "fallback"
    assert payload["particle"]["n_swarms"] == 10


def test_default_particle_auto_falls_back_on_cpu_with_warning(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RunSettings defaults enable particle auto and fall back on CPU without raising."""
    reporter = _RecordingReporter()

    def fail_tune(*args: Any, **kwargs: Any) -> Any:
        """Fail if the CPU fallback path attempts to probe."""
        del args, kwargs
        raise AssertionError("CPU auto fallback must not probe")

    monkeypatch.setattr(run_tuning_module, "tune_particle_count", fail_tune)
    defaults = RunSettings(
        run={"n_GALLOP_iters": 1, "device": "cpu", "seed": 123},
        optimiser={
            "find_lr": False,
            "n_LO_iters": 1,
            "n_cooldown": 1,
            "learning_rate_schedule": "constant",
            "lr": 0.01,
        },
        pso={"n_swarms": 2, "swarm_size": 4},
        backend={"backend": "reference", "allow_compile": False},
    )
    assert defaults.pso.particle_count_mode == "auto_throughput"
    runner = Runner(
        RunRequest(
            data_file=str(data_dir / "Famotidine.sdi"),
            source="DASH",
            zmatrices=[str(data_dir / "FOGVIG03_1.zmatrix")],
            settings=defaults,
            save_cif=False,
            save_trajectories=False,
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.particle_mode == "auto_throughput"
    assert resolution.particle_source is TuningSource.FALLBACK
    assert resolution.resolved_n_swarms == 2
    assert resolution.resolved_swarm_size == 4
    assert any(
        "Particle-count auto-tuning fell back" in warning
        for warning in reporter.warnings
    )
    payload = _strict_json(resolution.to_dict())
    assert payload["particle"]["source"] == "fallback"
    assert payload["particle"]["n_swarms"] == 2
    assert payload["particle"]["total_particles"] == 8


def test_particle_probe_repeats_with_resolved_triton_blocks_when_they_differ(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Particle probe is re-measured with run-resolved CUDA kernel blocks when they differ."""
    reporter = _RecordingReporter()
    selected = CandidateMeasurement(
        candidate=2000,
        throughput=2500.0,
        step_time_seconds=0.4,
        predicted_iteration_seconds=2.0,
        peak_memory_bytes=8192,
    )
    default_result = _particle_result(
        source=TuningSource.PROBE,
        selected_particles=2000,
        selected_swarm_size=100,
        n_swarms=20,
        selected_measurement=selected,
        measurements=(selected,),
        probe_triton_block_s=128,
        probe_intensity_blocks=(128, 16, 128, 8),
        probe_fast_trig=True,
    )
    resolved_result = _particle_result(
        source=TuningSource.PROBE,
        selected_particles=2000,
        selected_swarm_size=100,
        n_swarms=20,
        selected_measurement=selected,
        measurements=(selected,),
        probe_triton_block_s=64,
        probe_intensity_blocks=(32, 8, 64, 4),
        probe_fast_trig=False,
    )
    tune_calls: list[dict[str, Any]] = []

    def fake_tune(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleTuningResult:
        """Return the default-config result first, then the resolved-config result."""
        del structure_arg, settings_arg
        tune_calls.append(kwargs)
        return (
            resolved_result
            if kwargs.get("probe_triton_block_s") == 64
            else default_result
        )

    monkeypatch.setattr(run_tuning_module, "tune_particle_count", fake_tune)
    selection = _triton_selection(
        block_s=64,
        intensity_blocks=(32, 8, 64, 4),
        fast_trig=False,
        source=TuningSource.PROBE,
    )

    def allow_probe(**kwargs: Any) -> None:
        """Permit the active Triton probe path."""
        del kwargs
        return None

    monkeypatch.setattr(
        run_tuning_module, "_triton_probe_unavailable_reason", allow_probe
    )
    monkeypatch.setattr(
        run_tuning_module, "resolve_triton_blocks", lambda inputs, **k: selection
    )
    runner = Runner(
        _request(
            data_dir,
            pso={
                "n_swarms": 10,
                "swarm_size": 100,
                "particle_count_mode": "auto_throughput",
            },
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_s": 128,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert len(tune_calls) == 2
    assert tune_calls[1]["probe_triton_block_s"] == 64
    assert tune_calls[1]["probe_intensity_blocks"] == (32, 8, 64, 4)
    assert tune_calls[1]["probe_fast_trig"] is False
    payload = _strict_json(resolution.to_dict())
    particle = payload["particle"]
    assert particle["probe_triton"] == {
        "triton_block_s": 64,
        "intensity_blocks": [32, 8, 64, 4],
        "fast_trig": False,
    }
    assert particle["run_triton"] == {
        "triton_block_s": 64,
        "intensity_blocks": [32, 8, 64, 4],
        "fast_trig": False,
    }
    assert particle["triton_config_matches_run"] is True
    assert payload["triton"]["triton_block_s"] == 64


def test_triton_auto_resolves_once_and_forwards_to_local_loop(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolved Triton blocks reach settings, learning-rate search and local minimisation once."""
    _install_fake_swarm(monkeypatch)
    reporter = _RecordingReporter()
    selection = _triton_selection(
        block_s=64,
        intensity_blocks=(32, 8, 64, 4),
        fast_trig=False,
        source=TuningSource.PROBE,
    )
    resolve_calls: list[dict[str, Any]] = []

    def fake_resolve_triton(inputs: Any, **kwargs: Any) -> TritonBlockSelection:
        """Record Triton resolution arguments and return a fixed selection."""
        resolve_calls.append({"inputs": inputs, **kwargs})
        return selection

    def allow_probe(**kwargs: Any) -> None:
        """Permit the active Triton probe path in this test."""
        del kwargs
        return None

    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fake_resolve_triton)
    monkeypatch.setattr(
        run_tuning_module, "_triton_probe_unavailable_reason", allow_probe
    )
    minimise_calls: list[dict[str, Any]] = []
    find_lr_calls: list[dict[str, Any]] = []

    def fake_find_lr(structure: Any, **kwargs: Any) -> Any:
        """Record learning-rate search arguments and return a fixed sweep."""
        del structure
        find_lr_calls.append(kwargs)
        return runner_module.LearningRateSweep(
            trial_values=np.array([0.01, 0.02]),
            losses=np.array([2.0, 1.0]),
            multiplication_factor=0.75,
            learning_rate=0.015,
        )

    def fake_minimise(structure: Any, **kwargs: Any) -> RunResult:
        """Record local-minimisation arguments and return a typed result."""
        del structure
        minimise_calls.append(kwargs)
        external = np.asarray(kwargs["external"])
        internal = np.asarray(kwargs["internal"])
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=int(kwargs["run"]),
        )

    monkeypatch.setattr(
        runner_module.local_optimiser, "find_learning_rate", fake_find_lr
    )
    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    runner = Runner(
        _request(
            data_dir,
            run={"n_GALLOP_runs": 2, "n_GALLOP_iters": 2},
            optimiser={
                "find_lr": True,
                "find_lr_auto_mult": True,
                "torsion_shadowing": True,
                "shadow_iters": 1,
                "Z_prime": 7,
            },
            pso={"n_swarms": 1, "swarm_size": 4},
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_s": 128,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
        tuning_cache_dir=tmp_path,
    )
    first = runner.prepare_tuning()
    assert runner.prepare_tuning() is first
    result = runner.run()
    assert len(resolve_calls) == 1
    assert len(minimise_calls) == 4
    call = resolve_calls[0]
    assert call["inputs"].external.shape == (4, 7)
    assert call["inputs"].internal is not None
    assert call["inputs"].internal.shape == (4, 7)
    assert call["restraint_inputs"] is None
    assert call["asymmetric_frac_coords"] is None
    assert call["triton_block_s"] == 128
    assert call["triton_block_mode"] == "auto"
    assert call["intensity_triton_blocks"] == "auto"
    assert isinstance(call["fast_trig"], bool)
    assert isinstance(call["atom_major"], bool)
    assert call["cache_dir"] == tmp_path
    assert call["force_refresh"] is False
    assert runner.settings.triton_block_s == 64
    assert runner.request.settings.backend.triton_block_s == 128
    assert runner.settings.swarm_size == 4
    assert first.resolved_n_swarms == 1
    assert first.resolved_swarm_size == 4
    assert first.use_resolved_intensity_options is True
    assert len(find_lr_calls) == 1
    assert find_lr_calls[0]["settings"] is runner.settings
    assert find_lr_calls[0]["intensity_block_sizes"] == (32, 8, 64, 4)
    assert find_lr_calls[0]["intensity_fast_trig"] is False
    for minimise_call in minimise_calls:
        assert minimise_call["settings"].triton_block_s == 64
        assert minimise_call["settings"].swarm_size == 4
        assert minimise_call["intensity_block_sizes"] == (32, 8, 64, 4)
        assert minimise_call["intensity_fast_trig"] is False
    assert [item["settings"].torsion_shadowing for item in minimise_calls] == [
        True,
        False,
        True,
        False,
    ]
    assert reporter.phases == ["tuning", "learning_rate", "running"]
    assert reporter.warnings == []
    payload = _strict_json(result.metadata["tuning"])
    assert payload == runner.metadata["tuning"]
    triton = payload["triton"]
    assert isinstance(triton, dict)
    assert triton["triton_block_s"] == 64
    assert triton["intensity_blocks"] == [32, 8, 64, 4]
    assert triton["fast_trig"] is False
    families = triton["families"]
    assert families["sample_block"]["source"] == "probe"
    assert families["sample_block"]["selected_step_seconds"] == pytest.approx(0.08)
    assert families["sample_block"]["block_sizes"] == {"triton_block_s": 64}


def test_triton_auto_non_triton_path_uses_test_defaults_without_probing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPU reference runs resolve auto Triton modes to defaults with fallback provenance."""
    reporter = _RecordingReporter()

    def fail_resolve(*args: Any, **kwargs: Any) -> Any:
        """Fail if the Triton resolver or probe is called off the fused path."""
        del args, kwargs
        raise AssertionError("non-Triton paths must not probe")

    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fail_resolve)
    runner = Runner(
        _request(
            data_dir,
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_s": 64,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.triton_selection.triton_block_s == DEFAULT_SAMPLE_BLOCK_S
    assert (
        resolution.triton_selection.sample_block_result.provenance.source
        is TuningSource.FALLBACK
    )
    assert "CUDA" in str(
        resolution.triton_selection.sample_block_result.provenance.fallback_reason
    )
    assert (
        resolution.triton_selection.intensity_result.provenance.source
        is TuningSource.FALLBACK
    )
    assert resolution.use_resolved_intensity_options is True
    assert runner.settings.triton_block_s == DEFAULT_SAMPLE_BLOCK_S
    assert runner.settings.swarm_size == 4
    assert reporter.phases == ["tuning"]
    assert len(reporter.warnings) == 1
    assert "CUDA kernel block auto-tuning fell back" in reporter.warnings[0]
    assert "CUDA" in reporter.warnings[0]
    payload = _strict_json(resolution.to_dict())
    triton = payload["triton"]
    assert isinstance(triton, dict)
    assert triton["triton_block_s"] == DEFAULT_SAMPLE_BLOCK_S
    assert triton["families"]["sample_block"]["source"] == "fallback"
    assert "CUDA" in triton["families"]["sample_block"]["fallback_reason"]


def test_triton_intensity_auto_only_keeps_manual_sample_block(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Intensity-only auto mode falls back without replacing the manual sample block."""
    reporter = _RecordingReporter()

    def fail_resolve(*args: Any, **kwargs: Any) -> Any:
        """Fail if the non-Triton fallback path probes."""
        del args, kwargs
        raise AssertionError("non-Triton paths must not probe")

    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fail_resolve)
    runner = Runner(
        _request(
            data_dir,
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_s": 64,
                "triton_block_mode": "manual",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.triton_selection.triton_block_s == 64
    assert (
        resolution.triton_selection.sample_block_result.provenance.source
        is TuningSource.MANUAL
    )
    assert (
        resolution.triton_selection.intensity_result.provenance.source
        is TuningSource.FALLBACK
    )
    assert resolution.use_resolved_intensity_options is True
    assert runner.settings is runner._base_settings
    assert runner.settings.triton_block_s == 64
    assert reporter.phases == ["tuning"]
    assert len(reporter.warnings) == 1
    payload = _strict_json(resolution.to_dict())
    triton = payload["triton"]
    assert isinstance(triton, dict)
    assert triton["requested_modes"] == {
        "triton_block_mode": "manual",
        "intensity_triton_blocks": "auto",
    }
    families = triton["families"]
    assert families["sample_block"]["source"] == "manual"
    assert families["intensity_fast_trig"]["source"] == "fallback"


def test_triton_auto_multigpu_uses_test_defaults_without_probing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-GPU runs skip Triton probing and report tested-default fallback provenance."""
    reporter = _RecordingReporter()

    def fail_resolve(*args: Any, **kwargs: Any) -> Any:
        """Fail if multi-GPU Triton auto attempts to probe."""
        del args, kwargs
        raise AssertionError("multi-GPU Triton auto must not probe")

    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fail_resolve)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner_module, "cuda_arch", lambda _device: "sm_fake")
    runner = Runner(
        _request(
            data_dir,
            run={
                "device": "multi",
                "particle_division": [[0, 50.0], [1, 50.0]],
            },
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_s": 64,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
    )
    assert runner.use_multi_gpu is True
    resolution = runner.prepare_tuning()
    assert resolution.triton_selection.triton_block_s == DEFAULT_SAMPLE_BLOCK_S
    assert (
        resolution.triton_selection.sample_block_result.provenance.source
        is TuningSource.FALLBACK
    )
    assert "multi-GPU" in str(
        resolution.triton_selection.sample_block_result.provenance.fallback_reason
    )
    assert resolution.use_resolved_intensity_options is True
    assert runner.settings.triton_block_s == DEFAULT_SAMPLE_BLOCK_S
    assert reporter.phases == ["tuning"]
    assert len(reporter.warnings) == 1
    assert "multi-GPU" in reporter.warnings[0]
    payload = _strict_json(resolution.to_dict())
    triton = payload["triton"]
    assert isinstance(triton, dict)
    assert triton["families"]["sample_block"]["source"] == "fallback"


def test_triton_probe_reason_handles_reference_and_restraint_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe gate allows restraint-only fused tiers and rejects fully reference runs."""
    monkeypatch.setattr(run_tuning_module, "triton_available", lambda: True)
    base = Settings(
        backend="reference",
        allow_compile=False,
        device="cpu",
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
    )
    reason = run_tuning_module._triton_probe_unavailable_reason(
        settings=base,
        device=torch.device("cuda:0"),
        use_multi_gpu=False,
        geometry_backend="reference",
        intensity_backend="reference",
        has_restraints=False,
    )
    assert reason is not None
    assert "fused CUDA kernel backend" in reason
    assert "active restraint kernels" in reason
    fused_reason = run_tuning_module._triton_probe_unavailable_reason(
        settings=base,
        device=torch.device("cuda:0"),
        use_multi_gpu=False,
        geometry_backend="fused",
        intensity_backend="reference",
        has_restraints=False,
    )
    assert fused_reason is None
    auto_restraint = Settings(
        backend="auto",
        device="cpu",
        triton_block_mode="auto",
        intensity_triton_blocks="default",
    )
    restraint_reason = run_tuning_module._triton_probe_unavailable_reason(
        settings=auto_restraint,
        device=torch.device("cuda:0"),
        use_multi_gpu=False,
        geometry_backend="reference",
        intensity_backend="reference",
        has_restraints=True,
    )
    assert restraint_reason is None
    reference_restraint = Settings(
        backend="reference",
        device="cpu",
        triton_block_mode="auto",
        intensity_triton_blocks="default",
    )
    reference_reason = run_tuning_module._triton_probe_unavailable_reason(
        settings=reference_restraint,
        device=torch.device("cuda:0"),
        use_multi_gpu=False,
        geometry_backend="reference",
        intensity_backend="reference",
        has_restraints=True,
    )
    assert reference_reason is not None
    assert "active restraint kernels" in reference_reason
    inactive_restraint = run_tuning_module.triton_probe_unavailable_reason(
        is_multi_gpu=False,
        is_cuda=True,
        device_label="cuda:0",
        cuda_kernel_support=True,
        geometry_backend="reference",
        intensity_backend="reference",
        restraint_backend="fused",
        has_restraints=False,
    )
    assert inactive_restraint is not None


@pytest.mark.parametrize(
    ("global_backend", "expect_probe"),
    [("auto", True), ("reference", False)],
)
def test_validation_and_run_probe_gate_agree_for_reference_overrides_with_restraints(
    monkeypatch: pytest.MonkeyPatch,
    global_backend: str,
    expect_probe: bool,
) -> None:
    """Preflight warning and run probe gate agree for per-domain reference overrides."""
    from gallop.ui.capabilities import BackendPreview
    from gallop.ui.models import Issue
    from gallop.ui.validation import _tuning_issues

    monkeypatch.setattr(run_tuning_module, "triton_available", lambda: True)
    settings = _settings(
        run={"device": "auto"},
        pso={"particle_count_mode": "manual"},
        optimiser={
            "restraints": [
                {
                    "type": "distance",
                    "atom1": "C1",
                    "atom2": "C6",
                    "value": 2.0,
                    "weight": 0.5,
                }
            ]
        },
        backend={
            "backend": global_backend,
            "geometry_backend": "reference",
            "intensities_backend": "reference",
            "triton_block_mode": "auto",
            "intensity_triton_blocks": "auto",
        },
    )
    runtime_settings = Settings(
        backend=global_backend,
        geometry_backend="reference",
        intensities_backend="reference",
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
    )
    run_reason = run_tuning_module._triton_probe_unavailable_reason(
        settings=runtime_settings,
        device=torch.device("cuda:0"),
        use_multi_gpu=False,
        geometry_backend="reference",
        intensity_backend="reference",
        has_restraints=True,
    )
    preview = BackendPreview(
        requested=global_backend,
        resolved="reference",
        geometry_backend="reference",
        intensities_backend="reference",
        device="cuda:0",
        fused_available=True,
    )
    issues: list[Issue] = []
    _tuning_issues(settings, preview, issues)
    validation_issues = [
        issue for issue in issues if issue.code == "triton_auto_fallback"
    ]
    if expect_probe:
        assert run_reason is None
        assert validation_issues == []
    else:
        assert run_reason is not None
        assert len(validation_issues) == 2
        assert all(
            "fused CUDA kernel backend" in issue.message for issue in validation_issues
        )
        assert all("Triton" not in issue.message for issue in validation_issues)


def test_resolution_exposes_separate_particle_and_kernel_probe_budgets(
    data_dir: Path,
) -> None:
    """Resolution provenance reports particle and CUDA kernel probe budgets separately."""
    runner = Runner(
        _request(
            data_dir,
            pso={
                "n_swarms": 1,
                "swarm_size": 4,
                "particle_count_mode": "manual",
                "auto_probe_seconds": 12.5,
            },
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_mode": "manual",
                "intensity_triton_blocks": "default",
            },
        )
    )
    payload = _strict_json(runner.prepare_tuning().to_dict())
    budgets = payload["probe_budgets"]
    assert isinstance(budgets, dict)
    assert budgets["particle_probe_seconds"] == pytest.approx(12.5)
    assert budgets["cuda_kernel_candidate_timeout_seconds"] == pytest.approx(30.0)
    assert budgets["cuda_kernel_family_probe_time_budget_seconds"] == pytest.approx(
        120.0
    )
    assert budgets["cuda_kernel_probe_warmup"] == 2
    assert budgets["cuda_kernel_probe_repeats"] == 5


def test_triton_auto_probe_fallback_warns_with_reason(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback records returned during an active Triton probe emit a concise warning."""
    reporter = _RecordingReporter()

    def allow_probe(**kwargs: Any) -> None:
        """Permit the active probe path in this test."""
        del kwargs
        return None

    selection = _triton_selection(
        source=TuningSource.FALLBACK,
        fallback_reason="candidate timed out",
    )

    def fake_resolve(inputs: Any, **kwargs: Any) -> TritonBlockSelection:
        """Return a fallback Triton selection."""
        del inputs, kwargs
        return selection

    monkeypatch.setattr(
        run_tuning_module, "_triton_probe_unavailable_reason", allow_probe
    )
    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fake_resolve)
    runner = Runner(
        _request(
            data_dir,
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        ),
        reporter=reporter,
    )
    resolution = runner.prepare_tuning()
    assert resolution.triton_selection.triton_block_s == 64
    assert reporter.warnings
    assert "CUDA kernel block auto-tuning fell back" in reporter.warnings[0]
    assert "candidate timed out" in reporter.warnings[0]
    payload = _strict_json(resolution.to_dict())
    assert payload["warnings"] == reporter.warnings


def test_prepare_tuning_preserves_rng_state(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active Triton preparation restores Python, NumPy and PyTorch random state."""
    selection = _triton_selection(source=TuningSource.PROBE)

    def allow_probe(**kwargs: Any) -> None:
        """Permit the active probe path in this test."""
        del kwargs
        return None

    def fake_resolve(inputs: Any, **kwargs: Any) -> TritonBlockSelection:
        """Return a fixed Triton selection."""
        del inputs, kwargs
        return selection

    monkeypatch.setattr(
        run_tuning_module, "_triton_probe_unavailable_reason", allow_probe
    )
    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fake_resolve)
    runner = Runner(
        _request(
            data_dir,
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        )
    )
    before = _rng_state()
    runner.prepare_tuning()
    after = _rng_state()
    _assert_rng_state_equal(before, after)


def test_run_seed_preserves_manual_baseline_trajectory_after_tuning_preparation(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seeded auto-tuned run starts from the same operational positions as the manual baseline."""
    selection = _triton_selection(source=TuningSource.PROBE)

    def allow_probe(**kwargs: Any) -> None:
        """Permit the active probe path for the auto-tuned runner."""
        del kwargs
        return None

    def fake_resolve(inputs: Any, **kwargs: Any) -> TritonBlockSelection:
        """Return a fixed Triton selection."""
        del inputs, kwargs
        return selection

    monkeypatch.setattr(
        run_tuning_module, "_triton_probe_unavailable_reason", allow_probe
    )
    monkeypatch.setattr(run_tuning_module, "resolve_triton_blocks", fake_resolve)
    captured: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fake_minimise(structure: Any, **kwargs: Any) -> RunResult:
        """Capture the operational initial positions and return a typed result."""
        del structure
        external = np.asarray(kwargs["external"])
        internal = np.asarray(kwargs["internal"])
        captured[kwargs["settings"].triton_block_s] = (
            external.copy(),
            internal.copy(),
        )
        return RunResult(
            external=external,
            internal=internal,
            chisqd=np.ones(external.shape[0], dtype=np.float32),
            iteration=int(kwargs["run"]),
        )

    monkeypatch.setattr(runner_module.local_optimiser, "minimise", fake_minimise)
    baseline = Runner(
        _request(
            data_dir,
            run={"seed": 2468},
            pso={"n_swarms": 1, "swarm_size": 4},
            backend={"backend": "reference", "allow_compile": False},
        )
    )
    baseline.run()
    auto = Runner(
        _request(
            data_dir,
            run={"seed": 2468},
            pso={"n_swarms": 1, "swarm_size": 4},
            backend={
                "backend": "reference",
                "allow_compile": False,
                "triton_block_s": 128,
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
        )
    )
    auto.run()
    assert set(captured) == {128, 64}
    baseline_external, baseline_internal = captured[128]
    auto_external, auto_internal = captured[64]
    assert np.array_equal(baseline_external, auto_external)
    assert np.array_equal(baseline_internal, auto_internal)


def test_prepare_tuning_for_request_helper_returns_resolution(
    data_dir: Path, tmp_path: Path
) -> None:
    """The module-level helper prepares tuning from a request without optimisation."""
    resolution = prepare_tuning_for_request(
        _request(data_dir),
        tuning_cache_dir=tmp_path,
    )
    assert isinstance(resolution, RunTuningResolution)
    assert resolution.tuning_performed is False
    assert resolution.particle_source is TuningSource.MANUAL
    payload = _strict_json(resolution.to_dict())
    assert payload["cache_dir_present"] is True
    assert payload["cache_dir"] == str(tmp_path)


def test_resolve_run_tuning_direct_manual_resolution_uses_configured_values(
    data_dir: Path,
) -> None:
    """Direct resolution without a Runner returns configured manual/default values."""
    from gallop.core.crystal import Crystal
    from gallop.io.zmatrix import add_zmatrix

    structure = Crystal(name="manual_direct_tuning", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    settings = Settings(
        backend="reference",
        allow_compile=False,
        device="cpu",
        triton_block_s=32,
        triton_block_mode="manual",
        intensity_triton_blocks="default",
        n_swarms=2,
        swarm_size=5,
    )
    resolution = resolve_run_tuning(
        structure,
        settings,
        device=torch.device("cpu"),
        n_reflections=32,
        cache_dir=None,
    )
    assert resolution.resolved_particles == 10
    assert resolution.resolved_n_swarms == 2
    assert resolution.resolved_swarm_size == 5
    assert resolution.triton_selection.triton_block_s == 32
    assert resolution.apply_to_settings(settings) is settings
    assert resolution.to_dict()["cache_dir_present"] is False
