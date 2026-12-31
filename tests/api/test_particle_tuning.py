"""Tests for particle throughput probing, selection, cache and fallback paths."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import particle_tuning as tuning_module
from gallop.api.particle_tuning import (
    ParticleProbeResult,
    ParticleTuningValidationError,
    ProbeStopReason,
    _build_cache_key_payload,
    _CandidateProbeOutcome,
    _measure_real_candidate,
    _probe_candidates,
    _structure_fingerprint,
    generate_particle_candidates,
    probe_particle_throughput,
    tune_particle_count,
    validate_particle_tuning_context,
)
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim.settings import Settings
from gallop.tuning import (
    CandidateMeasurement,
    TuningCache,
    TuningSource,
)


def _famotidine(data_dir: Path) -> Crystal:
    """Build the repository-owned Famotidine structure for tuning tests."""
    structure = Crystal(name="Famotidine_tuning_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _auto_settings(**overrides: Any) -> Settings:
    """Build small automatic-tuning settings on the CPU reference backend."""
    values: dict[str, Any] = {
        "device": "auto",
        "backend": "reference",
        "allow_compile": False,
        "n_LO_iters": 8,
        "n_cooldown": 1,
        "learning_rate_schedule": "constant",
        "n_swarms": 10,
        "swarm_size": 100,
        "particle_count_mode": "auto_throughput",
        "auto_probe_seconds": 30.0,
        "auto_max_particles": 0,
        "auto_memory_fraction": 0.8,
    }
    values.update(overrides)
    return Settings(**values)


def _measurement(
    candidate: int,
    throughput: float,
    *,
    step_time_seconds: float | None = None,
    predicted_iteration_seconds: float | None = None,
    peak_memory_bytes: int | None = None,
) -> CandidateMeasurement:
    """Build one successful candidate measurement for tests."""
    return CandidateMeasurement(
        candidate=candidate,
        throughput=throughput,
        step_time_seconds=(0.001 if step_time_seconds is None else step_time_seconds),
        predicted_iteration_seconds=(
            0.5 if predicted_iteration_seconds is None else predicted_iteration_seconds
        ),
        peak_memory_bytes=peak_memory_bytes,
        succeeded=True,
    )


def _fake_cuda_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the single-CUDA validation and GPU metadata seams for CPU tests."""
    monkeypatch.setattr(
        tuning_module,
        "validate_particle_tuning_context",
        lambda settings, device=None: torch.device("cuda:0"),
    )
    monkeypatch.setattr(
        tuning_module,
        "_gpu_metadata",
        lambda device: {
            "name": "Fake Test GPU",
            "compute_capability": "sm_75",
            "total_memory_bytes": 6_000_000_000,
        },
    )


def test_validate_context_rejects_cpu_and_multi_gpu() -> None:
    """CPU and multi-GPU contexts raise the documented validation exception."""
    with pytest.raises(ParticleTuningValidationError, match="CUDA"):
        validate_particle_tuning_context(Settings(device="cpu"))
    with pytest.raises(ParticleTuningValidationError, match="multi-GPU"):
        validate_particle_tuning_context(
            Settings(
                device="multi",
                particle_division=((0, 50.0), (1, 50.0)),
            )
        )
    with pytest.raises(ParticleTuningValidationError, match="CUDA"):
        validate_particle_tuning_context(Settings(device="auto"), device="cpu")
    with pytest.raises(ParticleTuningValidationError, match="multi-GPU"):
        validate_particle_tuning_context(
            Settings(device="multi", particle_division=((0, 100.0),)),
            device="cuda:0",
        )


def test_generate_candidates_log_spaced_and_bounded() -> None:
    """Generated candidates are swarm multiples, bounded and include nearby counts."""
    candidates = generate_particle_candidates(10, 1000, max_particles=32000)
    assert candidates == (1000, 2000, 4000, 5000, 8000, 10000, 16000, 20000, 32000)
    assert all(candidate % 1000 == 0 for candidate in candidates)
    assert 20000 in generate_particle_candidates(10, 1000)
    assert generate_particle_candidates(10, 1000, max_candidates=4) == (
        1000,
        2000,
        4000,
        5000,
        8000,
        10000,
        20000,
        40000,
    )
    assert generate_particle_candidates(10, 1000, max_particles=500) == ()
    small_swarms = generate_particle_candidates(10, 100, max_particles=2000)
    assert small_swarms == (500, 1000, 2000)
    assert all(candidate % 100 == 0 for candidate in small_swarms)


def test_generate_candidates_rejects_invalid_bounds() -> None:
    """Invalid requested, swarm, cap or candidate-limit values raise ValueError."""
    with pytest.raises(ValueError):
        generate_particle_candidates(0, 1000)
    with pytest.raises(ValueError):
        generate_particle_candidates(10, 0)
    with pytest.raises(ValueError):
        generate_particle_candidates(10, 1000, max_particles=0)
    with pytest.raises(ValueError):
        generate_particle_candidates(10, 1000, max_candidates=0)


def test_probe_rejects_explicit_candidates_not_multiple_of_swarm_size(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit candidate totals must be positive whole multiples of swarm_size."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    with pytest.raises(ValueError, match="multiples of swarm_size"):
        probe_particle_throughput(
            structure,
            _auto_settings(swarm_size=1000),
            candidates=(1500, 2000),
        )


def test_pso_overhead_uses_candidate_derived_swarm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PSO overhead probing derives the candidate's swarm count from fixed swarm_size."""
    captured: list[tuple[int, int]] = []

    class _FakeSwarm:
        def __init__(
            self,
            *,
            crystal: Any,
            n_particles: int,
            n_swarms: int,
            settings: Any,
        ) -> None:
            """Record the constructed candidate population and derived swarms."""
            del crystal, settings
            captured.append((n_particles, n_swarms))

        def update_position(self, **kwargs: Any) -> None:
            """Accept one synthetic PSO update call."""
            del kwargs

    monkeypatch.setattr(tuning_module, "Swarm", _FakeSwarm)
    structure = SimpleNamespace(
        total_external_degrees_of_freedom=2,
        total_internal_degrees_of_freedom=2,
    )
    settings = _auto_settings(n_swarms=10, swarm_size=100)
    external = np.zeros((400, 2), dtype=np.float32)
    internal = np.zeros((400, 2), dtype=np.float32)
    overhead = tuning_module._measure_pso_overhead_seconds(
        structure,
        settings,
        400,
        external,
        internal,
        swarm_size=100,
        deadline=None,
        timed_steps=1,
    )
    assert overhead is not None
    assert overhead >= 0.0
    assert captured == [(400, 4)]


def test_probe_candidates_stops_on_plateau_and_tracks_best_pso() -> None:
    """A sub-threshold throughput gain stops the sweep and keeps best-PSO metadata."""
    outcomes = {
        1000: _CandidateProbeOutcome(_measurement(1000, 100.0), 0.001),
        2000: _CandidateProbeOutcome(_measurement(2000, 200.0), 0.002),
        4000: _CandidateProbeOutcome(_measurement(4000, 202.0), 0.004),
        8000: _CandidateProbeOutcome(_measurement(8000, 400.0), 0.008),
    }
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record called candidates and return the synthetic outcome."""
        calls.append(candidate)
        return outcomes[candidate]

    measurements, stop_reason, pso_overhead = _probe_candidates(
        (1000, 2000, 4000, 8000),
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
    )
    assert calls == [1000, 2000, 4000]
    assert [item.candidate for item in measurements] == [1000, 2000, 4000]
    assert stop_reason is ProbeStopReason.PLATEAU
    assert pso_overhead == pytest.approx(0.004)


def test_probe_candidates_memory_budget_marks_candidate_failed_and_stops() -> None:
    """A candidate exceeding the incremental memory budget is failed and stops larger probes."""
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record the candidate and return a high-memory successful measurement."""
        calls.append(candidate)
        return _CandidateProbeOutcome(
            _measurement(candidate, 1000.0, peak_memory_bytes=900),
            None,
        )

    measurements, stop_reason, _pso = _probe_candidates(
        (1000, 2000),
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=500,
        plateau_gain_threshold=0.03,
    )
    assert calls == [1000]
    assert len(measurements) == 1
    assert measurements[0].succeeded is False
    assert measurements[0].failure_reason is not None
    assert "memory budget" in measurements[0].failure_reason
    assert measurements[0].peak_memory_bytes == 900
    assert stop_reason is ProbeStopReason.MEMORY_BUDGET


def test_probe_candidates_oom_marks_failed_without_raising_or_continuing() -> None:
    """An OOM candidate is recorded as failed and larger candidates are not probed."""
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record the candidate and return a failed OOM measurement."""
        calls.append(candidate)
        return _CandidateProbeOutcome(
            CandidateMeasurement.failed(
                candidate, "out of memory: simulated", peak_memory_bytes=10
            ),
            None,
        )

    measurements, stop_reason, _pso = _probe_candidates(
        (1000, 2000),
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
    )
    assert calls == [1000]
    assert measurements[0].succeeded is False
    assert stop_reason is ProbeStopReason.OUT_OF_MEMORY


def test_probe_candidates_respects_time_budget_before_and_after_candidates() -> None:
    """The sweep stops without measuring when time is exhausted, or after a timed candidate."""
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record the candidate and return a successful measurement."""
        calls.append(candidate)
        return _CandidateProbeOutcome(_measurement(candidate, 100.0), None)

    empty_measurements, empty_reason, _pso = _probe_candidates(
        (1000, 2000),
        measure=measure,
        deadline=10.0,
        clock=lambda: 11.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
    )
    assert calls == []
    assert empty_measurements == ()
    assert empty_reason is ProbeStopReason.TIME_BUDGET

    clock_values = iter((0.0, 12.0))

    def advancing_clock() -> float:
        """Return the next preconfigured clock value."""
        return next(clock_values)

    measurements, reason, _pso = _probe_candidates(
        (1000, 2000),
        measure=measure,
        deadline=10.0,
        clock=advancing_clock,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
    )
    assert calls == [1000]
    assert len(measurements) == 1
    assert reason is ProbeStopReason.TIME_BUDGET


def test_probe_particle_throughput_mocked_cuda_orchestration_preserves_rng(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe orchestration reports memory budget, stop reason and preserves RNG state."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    monkeypatch.setattr(tuning_module, "_clear_cuda_cache", lambda: None)
    monkeypatch.setattr(
        tuning_module, "_cuda_free_memory", lambda device: 1_000_000_000
    )

    def fake_measure(
        structure_arg: Any, settings_arg: Any, candidate: int, **kwargs: Any
    ) -> _CandidateProbeOutcome:
        """Consume RNG and return a synthetic plateauing measurement."""
        del structure_arg, settings_arg, kwargs
        torch.rand(4)
        np.random.rand(4)
        throughput = 100.0 if candidate == 100 else 200.0
        if candidate == 400:
            throughput = 201.0
        return _CandidateProbeOutcome(
            _measurement(candidate, throughput, peak_memory_bytes=1_000),
            0.01,
        )

    monkeypatch.setattr(tuning_module, "_measure_real_candidate", fake_measure)
    torch_state_before = torch.get_rng_state()
    numpy_state_before = np.random.get_state()
    result = probe_particle_throughput(
        structure,
        _auto_settings(),
        candidates=(100, 200, 400, 800),
        warmup_steps=1,
        timed_steps=2,
        probe_seconds=30.0,
        memory_fraction=0.5,
    )
    assert [item.candidate for item in result.measurements] == [100, 200, 400]
    assert result.stop_reason is ProbeStopReason.PLATEAU
    assert result.memory_budget_bytes == 500_000_000
    assert result.gpu_name == "Fake Test GPU"
    assert result.device == "cuda:0"
    assert result.pso_overhead_seconds == pytest.approx(0.01)
    assert result.candidate_particles == (100, 200, 400, 800)
    assert torch.equal(torch.get_rng_state(), torch_state_before)
    assert np.random.get_state()[0] == numpy_state_before[0]
    assert np.array_equal(np.random.get_state()[1], numpy_state_before[1])


def test_tune_selects_plateau_and_populates_result(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tune selects the smallest 5%-plateau candidate and records iteration and memory data."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    measurements = (
        _measurement(
            10000, 2500.0, predicted_iteration_seconds=0.9, peak_memory_bytes=100
        ),
        _measurement(
            20000, 3100.0, predicted_iteration_seconds=0.5, peak_memory_bytes=200
        ),
        _measurement(
            40000, 3150.0, predicted_iteration_seconds=0.4, peak_memory_bytes=400
        ),
        _measurement(
            80000, 3200.0, predicted_iteration_seconds=0.3, peak_memory_bytes=800
        ),
    )
    probe_result = ParticleProbeResult(
        measurements=measurements,
        requested_particles=10000,
        requested_n_swarms=10,
        swarm_size=1000,
        n_local_iterations=8,
        device="cuda:0",
        gpu_name="Fake Test GPU",
        stop_reason=ProbeStopReason.COMPLETED,
        elapsed_seconds=0.2,
        memory_budget_bytes=1_000_000,
        pso_overhead_seconds=0.01,
        candidate_particles=(10000, 20000, 40000, 80000),
    )
    observed: dict[str, Any] = {}

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Capture tune arguments and return the synthetic probe result."""
        observed["structure"] = structure_arg
        observed["settings"] = settings_arg
        observed["kwargs"] = kwargs
        return probe_result

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=1000),
        cache_dir=tmp_path,
        n_reflections=16,
        profile=False,
    )
    assert result.selected_particles == 20000
    assert result.selected_swarm_size == 1000
    assert result.n_swarms == 20
    assert result.selected_measurement == measurements[1]
    assert result.measurements == measurements
    assert result.predicted_iteration_seconds == pytest.approx(0.5)
    assert result.predicted_throughput == pytest.approx(20000.0 / 0.5)
    assert result.peak_memory_bytes == 200
    assert result.provenance.source is TuningSource.PROBE
    assert result.provenance.cache_key is not None
    assert len(result.provenance.cache_key) == 64
    assert result.provenance.requested_mode == "auto_throughput"
    assert observed["structure"] is structure
    assert observed["kwargs"]["n_reflections"] == 16
    assert observed["kwargs"]["requested_n_swarms"] == 10
    assert list(tmp_path.glob("*.json"))


def test_tune_rounds_selected_candidate_to_nearest_swarm_size_multiple(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selected totals round to multiples of fixed swarm_size and respect max bound."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    measurement = _measurement(
        4003,
        5000.0,
        predicted_iteration_seconds=0.75,
        peak_memory_bytes=321,
    )
    probe_result = ParticleProbeResult(
        measurements=(measurement,),
        requested_particles=4000,
        requested_n_swarms=10,
        swarm_size=400,
        n_local_iterations=8,
        device="cuda:0",
        gpu_name="Fake Test GPU",
        stop_reason=ProbeStopReason.COMPLETED,
        elapsed_seconds=0.1,
        candidate_particles=(4003,),
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: probe_result,
    )
    result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=400),
        cache_dir=tmp_path,
    )
    assert result.selected_particles == 4000
    assert result.selected_swarm_size == 400
    assert result.n_swarms == 10
    assert result.selected_measurement is measurement

    bounded_result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=400, auto_max_particles=4001),
        cache_dir=None,
    )
    assert bounded_result.selected_particles == 4000
    assert bounded_result.selected_swarm_size == 400
    assert bounded_result.n_swarms == 10

    oversized = _measurement(5200, 6000.0, predicted_iteration_seconds=0.75)
    oversized_probe = ParticleProbeResult(
        measurements=(oversized,),
        requested_particles=4000,
        requested_n_swarms=10,
        swarm_size=400,
        n_local_iterations=8,
        device="cuda:0",
        gpu_name="Fake Test GPU",
        stop_reason=ProbeStopReason.COMPLETED,
        elapsed_seconds=0.1,
        candidate_particles=(5200,),
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: oversized_probe,
    )
    clamped_result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=400, auto_max_particles=4100),
        cache_dir=None,
    )
    assert clamped_result.selected_particles == 4000
    assert clamped_result.selected_swarm_size == 400
    assert clamped_result.n_swarms == 10


def test_tune_manual_mode_returns_manual_without_cuda_or_cache(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manual mode short-circuits before CUDA validation, probing or cache writes."""
    structure = _famotidine(data_dir)

    def fail_probe(*args: Any, **kwargs: Any) -> ParticleProbeResult:
        """Fail if manual mode unexpectedly probes."""
        del args, kwargs
        raise AssertionError("manual mode must not probe")

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fail_probe)
    result = tune_particle_count(
        structure,
        Settings(
            device="cpu", particle_count_mode="manual", n_swarms=10, swarm_size=100
        ),
        cache_dir=tmp_path,
    )
    assert result.selected_particles == 1000
    assert result.selected_swarm_size == 100
    assert result.provenance.source is TuningSource.MANUAL
    assert result.provenance.requested_mode == "manual"
    assert result.provenance.cache_key is None
    assert not list(tmp_path.glob("*.json"))


def test_tune_falls_back_cleanly_when_no_candidate_is_usable(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All-failed or empty probes return a manual fallback with a reason and no cache write."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    failed_measurements = (
        CandidateMeasurement.failed(1000, "out of memory: simulated"),
        CandidateMeasurement.failed(2000, "probe time budget exhausted"),
    )
    probe_result = ParticleProbeResult(
        measurements=failed_measurements,
        requested_particles=1000,
        requested_n_swarms=10,
        swarm_size=100,
        n_local_iterations=8,
        device="cuda:0",
        gpu_name="Fake Test GPU",
        stop_reason=ProbeStopReason.OUT_OF_MEMORY,
        elapsed_seconds=0.1,
        candidate_particles=(1000, 2000),
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: probe_result,
    )
    result = tune_particle_count(
        structure,
        _auto_settings(),
        cache_dir=tmp_path,
    )
    assert result.selected_particles == 1000
    assert result.selected_swarm_size == 100
    assert result.provenance.source is TuningSource.FALLBACK
    assert result.provenance.fallback_reason is not None
    assert "out of memory" in result.provenance.fallback_reason
    assert result.measurements == failed_measurements
    assert result.selected_measurement is None
    assert result.provenance.cache_key is not None
    assert not list(tmp_path.glob("*.json"))

    empty_probe = ParticleProbeResult(
        measurements=(),
        requested_particles=1000,
        requested_n_swarms=10,
        swarm_size=100,
        n_local_iterations=8,
        device="cuda:0",
        gpu_name="Fake Test GPU",
        stop_reason=ProbeStopReason.COMPLETED,
        elapsed_seconds=0.0,
        candidate_particles=(),
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: empty_probe,
    )
    empty_result = tune_particle_count(
        structure,
        _auto_settings(),
        cache_dir=None,
    )
    assert empty_result.provenance.source is TuningSource.FALLBACK
    assert empty_result.provenance.fallback_reason is not None
    assert "no candidate particle counts" in empty_result.provenance.fallback_reason


def test_tune_cache_hit_force_refresh_and_invalidation(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache hits reuse results; refresh, settings, dtype, GPU and restraint changes miss."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[int] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Count probe calls and return one deterministic successful candidate."""
        del structure_arg, settings_arg, kwargs
        probe_calls.append(len(probe_calls) + 1)
        measurement = _measurement(
            1000,
            2500.0,
            predicted_iteration_seconds=0.5,
            peak_memory_bytes=100,
        )
        return ParticleProbeResult(
            measurements=(measurement,),
            requested_particles=1000,
            requested_n_swarms=10,
            swarm_size=100,
            n_local_iterations=8,
            device="cuda:0",
            gpu_name="Fake Test GPU",
            stop_reason=ProbeStopReason.COMPLETED,
            elapsed_seconds=0.05,
            candidate_particles=(1000,),
        )

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    settings = _auto_settings()
    first = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert first.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1

    second = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert second.provenance.source is TuningSource.CACHE
    assert len(probe_calls) == 1
    assert second.selected_particles == first.selected_particles
    assert second.provenance.cache_key == first.provenance.cache_key
    assert second.provenance.cache_age_seconds is not None
    assert second.provenance.cache_age_seconds >= 0.0
    assert second.measurements == first.measurements

    refreshed = tune_particle_count(
        structure, settings, cache_dir=tmp_path, force_refresh=True
    )
    assert refreshed.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 2

    changed_loss = _auto_settings(loss="sse")
    loss_result = tune_particle_count(structure, changed_loss, cache_dir=tmp_path)
    assert loss_result.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 3
    assert len(list(tmp_path.glob("*.json"))) == 2

    dtype_result = tune_particle_count(
        structure, settings, cache_dir=tmp_path, dtype=torch.float64
    )
    assert dtype_result.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 4

    monkeypatch.setattr(
        tuning_module,
        "_gpu_metadata",
        lambda device: {
            "name": "Different Test GPU",
            "compute_capability": "sm_86",
            "total_memory_bytes": 12_000_000_000,
        },
    )
    gpu_result = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert gpu_result.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 5

    structure.add_restraint(
        {"type": "distance", "atom1": "C1", "atom2": "C6", "value": 2.0, "weight": 0.5}
    )
    restraint_result = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert restraint_result.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 6


def test_tune_treats_corrupt_cache_entries_as_misses(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed JSON and malformed payloads are recomputed as clean cache misses."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[int] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Count probe calls and return one deterministic measurement."""
        del structure_arg, settings_arg, kwargs
        probe_calls.append(len(probe_calls) + 1)
        measurement = _measurement(1000, 2500.0, peak_memory_bytes=50)
        return ParticleProbeResult(
            measurements=(measurement,),
            requested_particles=1000,
            requested_n_swarms=10,
            swarm_size=100,
            n_local_iterations=8,
            device="cuda:0",
            gpu_name="Fake Test GPU",
            stop_reason=ProbeStopReason.COMPLETED,
            elapsed_seconds=0.05,
            candidate_particles=(1000,),
        )

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    settings = _auto_settings()
    tune_particle_count(structure, settings, cache_dir=tmp_path)
    cache_file = next(tmp_path.glob("*.json"))
    cache_file.write_text("{not valid json", encoding="utf-8")
    recomputed = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert recomputed.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 2

    key = cache_file.stem
    cache = TuningCache(tmp_path)
    cache.write(
        key,
        {
            "layer": "particle_count_swarms",
            "payload_version": 2,
            "measurements": "not-a-list",
        },
    )
    payload_miss = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert payload_miss.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 3


def test_cache_key_payload_contains_documented_components(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache-key payload carries layer, schema, versions, GPU, runtime, backend and digests."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    payload = _build_cache_key_payload(
        structure,
        _auto_settings(),
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        n_reflections=16,
        profile=False,
        step=1,
        learning_rate=None,
        requested_n_swarms=10,
        probe_seconds=30.0,
        warmup_steps=1,
        timed_steps=2,
        plateau_gain_threshold=0.03,
        candidates=None,
    )
    assert payload["layer"] == "particle_count_swarms"
    assert payload["payload_version"] == 2
    assert payload["schema_version"] == 1
    assert payload["gallop_version"]
    assert payload["gpu"]["name"] == "Fake Test GPU"
    assert payload["gpu"]["compute_capability"] == "sm_75"
    assert payload["runtime"]["torch"] == torch.__version__
    assert payload["runtime"]["triton"]
    assert payload["backend"]["resolved_backend"] == "reference"
    assert payload["dtype"] == str(torch.float32)
    assert len(payload["structure_fingerprint"]) == 64
    assert len(payload["settings_fingerprint"]) == 64
    assert payload["requested_particles"] == 1000
    assert payload["requested_n_swarms"] == 10
    assert payload["swarm_size"] == 100
    other_requested = _build_cache_key_payload(
        structure,
        _auto_settings(),
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        n_reflections=16,
        profile=False,
        step=1,
        learning_rate=None,
        requested_n_swarms=20,
        probe_seconds=30.0,
        warmup_steps=1,
        timed_steps=2,
        plateau_gain_threshold=0.03,
        candidates=None,
    )
    assert other_requested["requested_n_swarms"] == 20
    assert other_requested["settings_fingerprint"] != payload["settings_fingerprint"]
    assert payload["layer"] == other_requested["layer"]
    assert other_requested != payload


def test_measure_real_candidate_runs_real_cpu_step_path(data_dir: Path) -> None:
    """The measurement helper drives the real local step path with median timing and prediction."""
    structure = _famotidine(data_dir)
    settings = _auto_settings(
        n_LO_iters=4,
        n_cooldown=1,
        n_swarms=2,
        swarm_size=8,
    )
    outcome = _measure_real_candidate(
        structure,
        settings,
        16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=8,
        profile=False,
        step=1,
        learning_rate=0.02,
        warmup_steps=1,
        timed_steps=2,
        deadline=None,
        memory_budget_bytes=None,
    )
    measurement = outcome.measurement
    assert measurement.succeeded is True
    assert measurement.candidate == 16
    assert measurement.step_time_seconds is not None
    assert measurement.step_time_seconds > 0.0
    assert measurement.throughput == pytest.approx(16.0 / measurement.step_time_seconds)
    assert measurement.predicted_iteration_seconds is not None
    assert measurement.predicted_iteration_seconds >= (
        measurement.step_time_seconds * settings.n_LO_iters
    )
    assert measurement.peak_memory_bytes is None
    assert outcome.pso_overhead_seconds is not None
    assert outcome.pso_overhead_seconds >= 0.0
    assert math.isfinite(measurement.throughput)


def test_structure_fingerprint_is_stable_across_dof_initialisation(
    data_dir: Path,
) -> None:
    """Fingerprinting before and after derived DoF totals are attached yields one key."""
    structure = Crystal(name="Famotidine_unresolved_dof", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    assert structure.total_degrees_of_freedom is None
    before = _structure_fingerprint(structure)
    structure.get_total_degrees_of_freedom(verbose=False)
    assert before == _structure_fingerprint(structure)


def test_measure_real_candidate_supports_restraints_and_profile(
    data_dir: Path,
) -> None:
    """The real CPU step path accepts attached restraints and profile chi-squared."""
    structure = _famotidine(data_dir)
    structure.add_restraint(
        {"type": "distance", "atom1": "C1", "atom2": "C6", "value": 2.0, "weight": 0.5}
    )
    settings = _auto_settings(n_LO_iters=4, n_cooldown=1, n_swarms=2, swarm_size=8)
    outcome = _measure_real_candidate(
        structure,
        settings,
        16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=8,
        profile=True,
        step=5,
        learning_rate=0.02,
        warmup_steps=1,
        timed_steps=1,
        deadline=None,
        memory_budget_bytes=None,
    )
    assert outcome.measurement.succeeded is True
    assert outcome.measurement.step_time_seconds is not None
    assert outcome.measurement.step_time_seconds > 0.0


def test_measure_real_candidate_handles_oom_and_expired_deadline(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OOM and expired deadlines return failed measurements instead of raising."""
    structure = _famotidine(data_dir)
    settings = _auto_settings(n_LO_iters=4, n_cooldown=1, n_swarms=2, swarm_size=8)

    def raise_oom(*args: Any, **kwargs: Any) -> Any:
        """Simulate a CUDA OOM during candidate preparation."""
        del args, kwargs
        raise torch.cuda.OutOfMemoryError("CUDA out of memory: simulated")

    monkeypatch.setattr(tuning_module, "prepare_run", raise_oom)
    oom_outcome = _measure_real_candidate(
        structure,
        settings,
        16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=8,
        profile=False,
        step=1,
        learning_rate=0.02,
        warmup_steps=1,
        timed_steps=2,
        deadline=None,
        memory_budget_bytes=None,
    )
    assert oom_outcome.measurement.succeeded is False
    assert oom_outcome.measurement.failure_reason is not None
    assert "out of memory" in oom_outcome.measurement.failure_reason

    monkeypatch.undo()
    budget_outcome = _measure_real_candidate(
        structure,
        settings,
        16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=8,
        profile=False,
        step=1,
        learning_rate=0.02,
        warmup_steps=1,
        timed_steps=2,
        deadline=0.0,
        memory_budget_bytes=None,
    )
    assert budget_outcome.measurement.succeeded is False
    assert budget_outcome.measurement.failure_reason is not None
    assert "time budget" in budget_outcome.measurement.failure_reason


@pytest.mark.cuda
def test_probe_particle_throughput_cuda_smoke(data_dir: Path, tmp_path: Path) -> None:
    """A tiny real CUDA probe returns positive timings, memory and swarm-aligned selection."""
    structure = _famotidine(data_dir)
    settings = _auto_settings(
        device="cuda:0",
        n_LO_iters=4,
        n_cooldown=1,
        n_swarms=2,
        swarm_size=50,
    )
    result = tune_particle_count(
        structure,
        settings,
        cache_dir=tmp_path,
        candidates=(50, 100),
        n_reflections=16,
        warmup_steps=1,
        timed_steps=2,
    )
    assert result.provenance.source is TuningSource.PROBE
    assert result.selected_swarm_size == settings.swarm_size
    assert result.n_swarms == result.selected_particles // settings.swarm_size
    successful = [item for item in result.measurements if item.succeeded]
    assert successful
    assert any(
        item.step_time_seconds is not None and item.step_time_seconds > 0.0
        for item in successful
    )
    assert any(
        item.peak_memory_bytes is not None and item.peak_memory_bytes > 0
        for item in successful
    )
