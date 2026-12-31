"""Tests for particle throughput probing, selection, cache and fallback paths."""

from __future__ import annotations

import json
import math
import random
import shutil
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.api import particle_tuning as tuning_module
from gallop.api.particle_tuning import (
    CANDIDATE_GENERATOR_VERSION,
    DEFAULT_PROBE_MIN_CANDIDATES,
    DEFAULT_PROBE_MIN_SAMPLES,
    DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    DEFAULT_PROBE_PLATEAU_GAIN,
    DEFAULT_PROBE_REPEATS,
    DEFAULT_PROBE_TIMED_STEPS,
    DEFAULT_PROBE_WARMUP_STEPS,
    PARTICLE_CACHE_PAYLOAD_VERSION,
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
from gallop.core.backends import BackendDomain, mark_fused_disabled, reset_fused_state
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim.settings import Settings
from gallop.tuning import (
    CandidateMeasurement,
    TuningCache,
    TuningSource,
    payload_fingerprint,
)


def _famotidine(data_dir: Path) -> Crystal:
    """Build the repository-owned Famotidine structure for tuning tests."""
    structure = Crystal(name="Famotidine_tuning_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _copied_famotidine(data_dir: Path, target_dir: Path) -> Crystal:
    """Copy Famotidine inputs into a fresh directory and build the structure there."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(data_dir.glob("Famotidine.*")):
        shutil.copyfile(source, target_dir / source.name)
    shutil.copyfile(data_dir / "FOGVIG03_1.zmatrix", target_dir / "FOGVIG03_1.zmatrix")
    structure = Crystal(name="Famotidine_copied", ignore_H_atoms=True)
    structure.add_data(str(target_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(target_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _auto_settings(**overrides: Any) -> Settings:
    """Build automatic-tuning settings on the CPU reference backend."""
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
    sample_count: int | None = 5,
    succeeded: bool = True,
    failure_reason: str | None = None,
) -> CandidateMeasurement:
    """Build one candidate measurement for tests."""
    return CandidateMeasurement(
        candidate=candidate,
        throughput=throughput,
        step_time_seconds=(0.001 if step_time_seconds is None else step_time_seconds),
        predicted_iteration_seconds=(
            0.5 if predicted_iteration_seconds is None else predicted_iteration_seconds
        ),
        peak_memory_bytes=peak_memory_bytes,
        sample_count=sample_count,
        succeeded=succeeded,
        failure_reason=failure_reason,
    )


def _probe_result(
    measurements: tuple[CandidateMeasurement, ...],
    *,
    swarm_size: int = 100,
    stop_reason: ProbeStopReason = ProbeStopReason.COMPLETED,
    elapsed_seconds: float = 0.25,
    n_local_iterations: int = 8,
    probe_triton_block_s: int | None = 128,
    probe_intensity_blocks: tuple[int, int, int, int] | None = (128, 16, 128, 8),
    probe_fast_trig: bool | None = True,
) -> ParticleProbeResult:
    """Build a synthetic probe result with the current result contract."""
    return ParticleProbeResult(
        measurements=measurements,
        swarm_size=swarm_size,
        n_local_iterations=n_local_iterations,
        device="cuda:0",
        gpu_name="Fake Test GPU",
        stop_reason=stop_reason,
        elapsed_seconds=elapsed_seconds,
        memory_budget_bytes=1_000_000,
        candidate_particles=tuple(item.candidate for item in measurements),
        probe_triton_block_s=probe_triton_block_s,
        probe_intensity_blocks=probe_intensity_blocks,
        probe_fast_trig=probe_fast_trig,
    )


def _fake_cuda_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch single-CUDA validation and GPU metadata seams for CPU tests."""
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


def test_default_probe_constants_are_robust() -> None:
    """Production defaults use robust sampling, confirmed plateaus and versioned payloads."""
    assert DEFAULT_PROBE_WARMUP_STEPS >= 3
    assert DEFAULT_PROBE_TIMED_STEPS >= 15
    assert DEFAULT_PROBE_REPEATS >= 3
    assert DEFAULT_PROBE_MIN_SAMPLES == 3
    assert DEFAULT_PROBE_PLATEAU_CONFIRMATIONS == 3
    assert DEFAULT_PROBE_MIN_CANDIDATES >= 5
    assert DEFAULT_PROBE_PLATEAU_GAIN == 0.03
    assert PARTICLE_CACHE_PAYLOAD_VERSION == 5
    assert CANDIDATE_GENERATOR_VERSION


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


def test_generate_candidates_fixed_whole_swarm_grid() -> None:
    """Generated candidates form the fixed whole-swarm grid independent of n_swarms."""
    candidates = generate_particle_candidates(1000, max_particles=64000)
    assert candidates == (
        1000,
        2000,
        4000,
        5000,
        8000,
        10000,
        16000,
        20000,
        32000,
        40000,
        64000,
    )
    assert all(candidate % 1000 == 0 for candidate in candidates)
    assert generate_particle_candidates(1000, max_candidates=4) == (
        1000,
        2000,
        4000,
        5000,
    )
    assert generate_particle_candidates(1000, max_particles=500) == ()
    small_swarms = generate_particle_candidates(100, max_particles=2000)
    assert small_swarms == (100, 200, 400, 500, 800, 1000, 1600, 2000)
    capped = generate_particle_candidates(1000, max_particles=35000)
    assert capped[-1] == 35000
    assert 20000 in generate_particle_candidates(1000)


def test_generate_candidates_rejects_invalid_bounds() -> None:
    """Invalid swarm, cap or candidate-limit values raise ValueError."""
    with pytest.raises(ValueError):
        generate_particle_candidates(0)
    with pytest.raises(ValueError):
        generate_particle_candidates(1000, max_particles=0)
    with pytest.raises(ValueError):
        generate_particle_candidates(1000, max_candidates=0)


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


def test_probe_candidates_confirms_plateau_over_running_best() -> None:
    """Three consecutive non-improving candidates stop the sweep after five successes."""
    outcomes = {
        1000: _CandidateProbeOutcome(_measurement(1000, 100.0)),
        2000: _CandidateProbeOutcome(_measurement(2000, 200.0)),
        4000: _CandidateProbeOutcome(_measurement(4000, 195.0)),
        8000: _CandidateProbeOutcome(_measurement(8000, 190.0)),
        16000: _CandidateProbeOutcome(_measurement(16000, 185.0)),
        32000: _CandidateProbeOutcome(_measurement(32000, 400.0)),
    }
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record called candidates and return the synthetic outcome."""
        calls.append(candidate)
        return outcomes[candidate]

    measurements, stop_reason = _probe_candidates(
        (1000, 2000, 4000, 8000, 16000, 32000),
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
    )
    assert calls == [1000, 2000, 4000, 8000, 16000]
    assert [item.candidate for item in measurements] == [
        1000,
        2000,
        4000,
        8000,
        16000,
    ]
    assert stop_reason is ProbeStopReason.PLATEAU


def test_probe_candidates_small_positive_gains_do_not_stop_before_jump() -> None:
    """A +1%, +1% weak-gain run still reaches a later 16000-particle jump."""
    outcomes = {
        1000: _CandidateProbeOutcome(_measurement(1000, 100.0)),
        2000: _CandidateProbeOutcome(_measurement(2000, 200.0)),
        4000: _CandidateProbeOutcome(_measurement(4000, 202.0)),
        8000: _CandidateProbeOutcome(_measurement(8000, 204.0)),
        16000: _CandidateProbeOutcome(_measurement(16000, 400.0)),
    }
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record called candidates and return the synthetic outcome."""
        calls.append(candidate)
        return outcomes[candidate]

    measurements, stop_reason = _probe_candidates(
        (1000, 2000, 4000, 8000, 16000),
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
    )
    assert calls == [1000, 2000, 4000, 8000, 16000]
    assert stop_reason is ProbeStopReason.COMPLETED
    selected = tuning_module.select_best_candidate(measurements)
    assert selected is not None
    assert selected.candidate == 16000


def test_probe_candidates_monotone_micro_noise_plateaus_bounded() -> None:
    """Monotone +0.1% micro-noise stops after a bounded number of candidates."""
    candidates = (1000, 2000, 4000, 8000, 16000, 32000)
    throughputs = tuple(1000.0 * (1.001**index) for index in range(len(candidates)))
    outcomes = {
        candidate: _CandidateProbeOutcome(_measurement(candidate, throughput))
        for candidate, throughput in zip(candidates, throughputs)
    }
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record called candidates and return the micro-noise outcome."""
        calls.append(candidate)
        return outcomes[candidate]

    measurements, stop_reason = _probe_candidates(
        candidates,
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
    )
    assert stop_reason is ProbeStopReason.PLATEAU
    assert calls == list(candidates[:5])
    assert len(measurements) == 5


def test_probe_candidates_plateau_gain_threshold_controls_streak_reset() -> None:
    """Gains above plateau_gain_threshold reset confirmations; gains below do not."""
    candidates = (1000, 2000, 4000, 8000, 16000, 32000, 64000)
    throughputs = tuple(1000.0 * (1.02**index) for index in range(len(candidates)))
    outcomes = {
        candidate: _CandidateProbeOutcome(_measurement(candidate, throughput))
        for candidate, throughput in zip(candidates, throughputs)
    }

    def run_with_threshold(threshold: float) -> tuple[list[int], ProbeStopReason]:
        """Probe the +2% curve with one plateau tolerance and return calls/reason."""
        calls: list[int] = []

        def measure(candidate: int) -> _CandidateProbeOutcome:
            """Record called candidates and return the +2% outcome."""
            calls.append(candidate)
            return outcomes[candidate]

        _measurements, reason = _probe_candidates(
            candidates,
            measure=measure,
            deadline=None,
            clock=lambda: 0.0,
            memory_budget_bytes=None,
            plateau_gain_threshold=threshold,
        )
        return calls, reason

    weak_calls, weak_reason = run_with_threshold(0.03)
    assert weak_calls == list(candidates[:5])
    assert weak_reason is ProbeStopReason.PLATEAU

    strong_calls, strong_reason = run_with_threshold(0.01)
    assert strong_calls == list(candidates)
    assert strong_reason is ProbeStopReason.COMPLETED


def test_probe_candidates_minimum_candidates_blocks_early_plateau() -> None:
    """A plateau is not accepted until the minimum successful candidate count is reached."""
    outcomes = {
        1000: _CandidateProbeOutcome(_measurement(1000, 100.0)),
        2000: _CandidateProbeOutcome(_measurement(2000, 101.0)),
        4000: _CandidateProbeOutcome(_measurement(4000, 101.0)),
        8000: _CandidateProbeOutcome(_measurement(8000, 101.0)),
    }
    measurements, stop_reason = _probe_candidates(
        (1000, 2000, 4000, 8000),
        measure=lambda candidate: outcomes[candidate],
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
        min_candidates=4,
    )
    assert [item.candidate for item in measurements] == [1000, 2000, 4000, 8000]
    assert stop_reason is ProbeStopReason.PLATEAU


def test_probe_candidates_replays_recorded_knife_edge_without_early_stop() -> None:
    """Recorded Verapamil-style 4k/5k dip does not truncate before 20k."""
    candidates = (
        1000,
        2000,
        4000,
        5000,
        8000,
        10000,
        16000,
        20000,
        32000,
    )
    throughputs = (
        505_753.0,
        1_070_800.0,
        1_665_134.0,
        1_683_482.0,
        1_999_634.0,
        2_092_988.0,
        2_186_934.0,
        2_683_867.0,
        2_099_111.0,
    )
    outcomes = {
        candidate: _CandidateProbeOutcome(_measurement(candidate, throughput))
        for candidate, throughput in zip(candidates, throughputs)
    }
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record every candidate the sweep attempts."""
        calls.append(candidate)
        return outcomes[candidate]

    measurements, stop_reason = _probe_candidates(
        candidates,
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
    )
    assert calls == list(candidates)
    assert 20000 in calls
    assert stop_reason is ProbeStopReason.COMPLETED
    selected = tuning_module.select_best_candidate(measurements)
    assert selected is not None
    assert selected.candidate == 20000


def test_probe_candidates_recorded_cases_keep_expected_selection() -> None:
    """Recorded run curves select the highest-throughput (argmax) candidate."""
    cases = [
        (
            (1000, 2000, 4000, 8000, 16000),
            (463_173.5, 1_039_481.6, 1_425_010.9, 2_074_603.8, 2_099_248.5),
            16000,
        ),
        (
            (1000, 2000, 4000, 5000, 8000, 10000, 16000),
            (
                281_501.7,
                347_547.3,
                395_350.5,
                480_041.3,
                528_873.4,
                614_530.5,
                622_527.5,
            ),
            16000,
        ),
        (
            (1000, 2000, 4000, 8000, 16000, 32000),
            (253_660.6, 311_180.7, 410_567.7, 496_858.2, 630_722.5, 558_247.3),
            16000,
        ),
    ]
    for candidates, throughputs, expected in cases:
        outcomes = {
            candidate: _CandidateProbeOutcome(_measurement(candidate, throughput))
            for candidate, throughput in zip(candidates, throughputs)
        }
        measurements, _reason = _probe_candidates(
            candidates,
            measure=lambda candidate, data=outcomes: data[candidate],
            deadline=None,
            clock=lambda: 0.0,
            memory_budget_bytes=None,
            plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
        )
        selected = tuning_module.select_best_candidate(measurements)
        assert selected is not None
        assert selected.candidate == expected


def test_probe_candidates_survives_deterministic_noise() -> None:
    """A rising curve with ±2% noise still probes through to the 20k candidate."""
    candidates = (
        1000,
        2000,
        4000,
        5000,
        8000,
        10000,
        16000,
        20000,
        32000,
    )
    base = (
        505_753.0,
        1_070_800.0,
        1_665_134.0,
        1_683_482.0,
        1_999_634.0,
        2_092_988.0,
        2_186_934.0,
        2_683_867.0,
        2_099_111.0,
    )
    rng = np.random.default_rng(17)
    for _draw in range(5):
        noise = rng.uniform(0.98, 1.02, size=len(base))
        outcomes = {
            candidate: _CandidateProbeOutcome(
                _measurement(candidate, float(throughput * factor))
            )
            for candidate, throughput, factor in zip(candidates, base, noise)
        }
        calls: list[int] = []

        def measure(
            candidate: int, data: dict[int, _CandidateProbeOutcome] = outcomes
        ) -> _CandidateProbeOutcome:
            """Record the candidate and return noisy throughput data."""
            calls.append(candidate)
            return data[candidate]

        measurements, _reason = _probe_candidates(
            candidates,
            measure=measure,
            deadline=None,
            clock=lambda: 0.0,
            memory_budget_bytes=None,
            plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
        )
        assert 20000 in calls
        assert any(item.succeeded for item in measurements)


def test_probe_candidates_memory_budget_marks_candidate_failed_and_stops() -> None:
    """A candidate exceeding the incremental memory budget is failed and stops larger probes."""
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record the candidate and return a high-memory successful measurement."""
        calls.append(candidate)
        return _CandidateProbeOutcome(
            _measurement(candidate, 1000.0, peak_memory_bytes=900)
        )

    measurements, stop_reason = _probe_candidates(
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


def test_probe_candidates_pre_estimate_stops_before_oversized_allocation() -> None:
    """Linear memory growth pre-estimation stops before a candidate exceeds budget."""
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record the candidate and return a memory measurement within budget."""
        calls.append(candidate)
        return _CandidateProbeOutcome(
            _measurement(candidate, 1000.0, peak_memory_bytes=300)
        )

    measurements, stop_reason = _probe_candidates(
        (1000, 2000, 4000),
        measure=measure,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=500,
        plateau_gain_threshold=0.03,
    )
    assert calls == [1000]
    assert len(measurements) == 1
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
            )
        )

    measurements, stop_reason = _probe_candidates(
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


def test_probe_candidates_low_sample_candidate_is_failed_and_not_selected() -> None:
    """A successful measurement with fewer than three samples is rejected."""
    low = _CandidateProbeOutcome(_measurement(1000, 9999.0, sample_count=2))
    measurements, stop_reason = _probe_candidates(
        (1000,),
        measure=lambda candidate: low,
        deadline=None,
        clock=lambda: 0.0,
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
    )
    assert len(measurements) == 1
    assert measurements[0].succeeded is False
    assert measurements[0].failure_reason is not None
    assert "insufficient timed samples" in measurements[0].failure_reason
    assert stop_reason is ProbeStopReason.INSUFFICIENT_SAMPLES
    assert tuning_module.select_best_candidate(measurements) is None


def test_probe_candidates_respects_time_budget_before_and_after_candidates() -> None:
    """The sweep stops without measuring when time is exhausted, or after a timed candidate."""
    calls: list[int] = []

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record the candidate and return a successful measurement."""
        calls.append(candidate)
        return _CandidateProbeOutcome(_measurement(candidate, 100.0))

    empty_measurements, empty_reason = _probe_candidates(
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

    clock_values = iter((0.0, 12.0, 12.0))

    def advancing_clock() -> float:
        """Return the next preconfigured clock value."""
        return next(clock_values)

    measurements, reason = _probe_candidates(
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


def test_probe_candidates_time_budget_reserves_minimum_samples() -> None:
    """A candidate is not started when remaining budget cannot cover minimum samples."""
    calls: list[int] = []
    outcomes = {
        1000: _CandidateProbeOutcome(_measurement(1000, 100.0, step_time_seconds=2.0)),
        2000: _CandidateProbeOutcome(_measurement(2000, 200.0)),
    }
    now = [0.0]

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Record called candidates and advance the simulated clock."""
        calls.append(candidate)
        now[0] = 1.0
        return outcomes[candidate]

    measurements, stop_reason = _probe_candidates(
        (1000, 2000),
        measure=measure,
        deadline=5.0,
        clock=lambda: now[0],
        memory_budget_bytes=None,
        plateau_gain_threshold=0.03,
        warmup_steps=3,
        min_timed_samples=3,
    )
    assert calls == [1000]
    assert len(measurements) == 1
    assert stop_reason is ProbeStopReason.TIME_BUDGET


def test_probe_particle_throughput_mocked_cuda_orchestration_preserves_rng(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe orchestration reports memory budget, stop reason, config and preserves RNG."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    monkeypatch.setattr(tuning_module, "_clear_cuda_cache", lambda: None)
    monkeypatch.setattr(
        tuning_module, "_cuda_free_memory", lambda device: 1_000_000_000
    )
    monkeypatch.setattr(
        tuning_module,
        "_resolve_probe_triton_config",
        lambda settings: (64, (32, 8, 64, 4), False),
    )

    def fake_measure(
        structure_arg: Any, settings_arg: Any, candidate: int, **kwargs: Any
    ) -> _CandidateProbeOutcome:
        """Consume RNG and return a synthetic plateauing measurement."""
        del structure_arg, settings_arg, kwargs
        torch.rand(4)
        np.random.rand(4)
        throughput = 100.0 if candidate == 100 else 200.0
        if candidate == 800:
            throughput = 190.0
        return _CandidateProbeOutcome(
            _measurement(candidate, throughput, peak_memory_bytes=1_000)
        )

    monkeypatch.setattr(tuning_module, "_measure_real_candidate", fake_measure)
    torch_state_before = torch.get_rng_state()
    numpy_state_before = np.random.get_state()
    python_state_before = random.getstate()
    result = probe_particle_throughput(
        structure,
        _auto_settings(),
        candidates=(100, 200, 400, 800),
        warmup_steps=1,
        timed_steps=3,
        probe_seconds=30.0,
        memory_fraction=0.5,
        plateau_confirmations=2,
        min_candidates=4,
    )
    assert [item.candidate for item in result.measurements] == [100, 200, 400, 800]
    assert result.stop_reason is ProbeStopReason.PLATEAU
    assert result.memory_budget_bytes == 500_000_000
    assert result.gpu_name == "Fake Test GPU"
    assert result.device == "cuda:0"
    assert result.candidate_particles == (100, 200, 400, 800)
    assert result.probe_triton_block_s == 64
    assert result.probe_intensity_blocks == (32, 8, 64, 4)
    assert result.probe_fast_trig is False
    numpy_state_after = np.random.get_state()
    assert torch.equal(torch.get_rng_state(), torch_state_before)
    assert random.getstate() == python_state_before
    assert numpy_state_after[0] == numpy_state_before[0]
    assert np.array_equal(numpy_state_after[1], numpy_state_before[1])
    assert numpy_state_after[2:] == numpy_state_before[2:]


def test_tune_selects_plateau_and_populates_result(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tune selects on per-step throughput and records local-phase prediction and memory."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    measurements = (
        _measurement(
            10000,
            2500.0,
            step_time_seconds=0.004,
            predicted_iteration_seconds=0.032,
            peak_memory_bytes=100,
        ),
        _measurement(
            20000,
            3100.0,
            step_time_seconds=0.0064516,
            predicted_iteration_seconds=0.0516,
            peak_memory_bytes=200,
        ),
        _measurement(
            40000,
            3150.0,
            step_time_seconds=0.0127,
            predicted_iteration_seconds=0.1016,
            peak_memory_bytes=400,
        ),
        _measurement(
            80000,
            3200.0,
            step_time_seconds=0.025,
            predicted_iteration_seconds=0.2,
            peak_memory_bytes=800,
        ),
    )
    probe_result = _probe_result(
        measurements,
        swarm_size=1000,
        stop_reason=ProbeStopReason.PLATEAU,
        elapsed_seconds=3.5,
        probe_triton_block_s=64,
        probe_intensity_blocks=(32, 8, 64, 4),
        probe_fast_trig=False,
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
    assert result.selected_particles == 80000
    assert result.selected_swarm_size == 1000
    assert result.n_swarms == 80
    assert result.selected_measurement == measurements[3]
    assert result.measurements == measurements
    assert result.predicted_iteration_seconds == pytest.approx(0.2)
    assert result.predicted_throughput == pytest.approx(3200.0)
    assert result.predicted_throughput == pytest.approx(
        result.selected_measurement.throughput
    )
    assert result.peak_memory_bytes == 800
    assert result.provenance.source is TuningSource.PROBE
    assert result.provenance.cache_key is not None
    assert len(result.provenance.cache_key) == 64
    assert result.provenance.requested_mode == "auto_throughput"
    assert result.stop_reason == "plateau"
    assert result.probe_elapsed_seconds == pytest.approx(3.5)
    assert result.probe_triton_block_s == 64
    assert result.probe_intensity_blocks == (32, 8, 64, 4)
    assert result.probe_fast_trig is False
    assert observed["structure"] is structure
    assert observed["kwargs"]["n_reflections"] == 16
    assert "requested_n_swarms" not in observed["kwargs"]
    cache_payload = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "requested_n_swarms" not in cache_payload
    assert "requested_particles" not in cache_payload
    assert "probe_triton_block_s" in cache_payload


def test_tune_selection_uses_per_step_throughput_not_iteration_time(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selection and reported throughput both use per-local-step particles/s."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    measurements = (
        _measurement(
            1000,
            1000.0,
            step_time_seconds=0.001,
            predicted_iteration_seconds=0.008,
            peak_memory_bytes=10,
        ),
        _measurement(
            2000,
            1500.0,
            step_time_seconds=0.0013333,
            predicted_iteration_seconds=0.01067,
            peak_memory_bytes=20,
        ),
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: _probe_result(measurements, swarm_size=100),
    )
    result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=100),
        cache_dir=tmp_path,
    )
    assert result.selected_particles == 2000
    assert result.predicted_throughput == pytest.approx(1500.0)
    assert result.predicted_iteration_seconds == pytest.approx(0.01067)


def test_tune_max_particles_filter_keeps_selected_timing_and_count_consistent(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Candidates above the max bound cannot leak into selected count or timing."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    within = _measurement(
        4000,
        2000.0,
        step_time_seconds=0.002,
        predicted_iteration_seconds=0.016,
        peak_memory_bytes=100,
    )
    above = _measurement(
        6000,
        9999.0,
        step_time_seconds=0.0006,
        predicted_iteration_seconds=0.0048,
        peak_memory_bytes=200,
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: _probe_result((within, above), swarm_size=100),
    )
    result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=100, auto_max_particles=5000),
        cache_dir=tmp_path,
    )
    assert result.provenance.source is TuningSource.PROBE
    assert result.selected_particles == 4000
    assert result.n_swarms == 40
    assert result.selected_measurement is within
    assert result.predicted_iteration_seconds == pytest.approx(0.016)
    assert result.predicted_throughput == pytest.approx(2000.0)
    assert result.peak_memory_bytes == 100

    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: _probe_result((above,), swarm_size=100),
    )
    fallback = tune_particle_count(
        structure,
        _auto_settings(swarm_size=100, n_swarms=2, auto_max_particles=5000),
        cache_dir=None,
    )
    assert fallback.provenance.source is TuningSource.FALLBACK
    assert fallback.selected_particles == 200
    assert fallback.selected_measurement is None
    assert fallback.provenance.fallback_reason is not None


def test_tune_rejects_non_whole_swarm_selected_candidate_cleanly(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A misaligned synthetic candidate falls back instead of mixing count and timing."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    bad = _measurement(4003, 5000.0, predicted_iteration_seconds=0.75)
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: _probe_result((bad,), swarm_size=400),
    )
    result = tune_particle_count(
        structure,
        _auto_settings(swarm_size=400, n_swarms=2),
        cache_dir=None,
    )
    assert result.provenance.source is TuningSource.FALLBACK
    assert result.selected_particles == 800
    assert result.n_swarms == 2
    assert result.selected_swarm_size == 400
    assert result.provenance.fallback_reason is not None
    assert "whole multiple" in result.provenance.fallback_reason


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
    assert result.n_swarms == 10
    assert result.provenance.source is TuningSource.MANUAL
    assert result.provenance.requested_mode == "manual"
    assert result.provenance.cache_key is None
    assert result.stop_reason is None
    assert result.probe_elapsed_seconds is None
    assert not list(tmp_path.glob("*.json"))


def test_tune_falls_back_cleanly_on_cpu_and_multi_gpu(
    data_dir: Path, tmp_path: Path
) -> None:
    """Auto mode on CPU or multi-GPU returns configured manual counts with a reason."""
    structure = _famotidine(data_dir)
    cpu = tune_particle_count(
        structure,
        _auto_settings(device="cpu", n_swarms=3, swarm_size=100),
        cache_dir=tmp_path,
    )
    assert cpu.provenance.source is TuningSource.FALLBACK
    assert cpu.provenance.fallback_reason is not None
    assert "CUDA" in cpu.provenance.fallback_reason
    assert cpu.selected_particles == 300
    assert cpu.n_swarms == 3
    assert cpu.selected_swarm_size == 100
    assert cpu.provenance.cache_key is None
    assert not list(tmp_path.glob("*.json"))

    multi = tune_particle_count(
        structure,
        _auto_settings(
            device="multi",
            particle_division=((0, 50.0), (1, 50.0)),
            n_swarms=4,
            swarm_size=100,
        ),
        cache_dir=tmp_path,
    )
    assert multi.provenance.source is TuningSource.FALLBACK
    assert multi.provenance.fallback_reason is not None
    assert "multi-GPU" in multi.provenance.fallback_reason
    assert multi.selected_particles == 400
    assert multi.n_swarms == 4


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
    probe_result = _probe_result(
        failed_measurements,
        stop_reason=ProbeStopReason.OUT_OF_MEMORY,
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
    assert result.stop_reason == "out_of_memory"
    assert result.probe_elapsed_seconds == pytest.approx(0.25)
    assert not list(tmp_path.glob("*.json"))

    empty_probe = _probe_result((), stop_reason=ProbeStopReason.COMPLETED)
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


def test_tune_falls_back_cleanly_on_non_oom_probe_failure(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-OOM probe/runtime exceptions become fallback results instead of raising."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)

    def fail_probe(*args: Any, **kwargs: Any) -> ParticleProbeResult:
        """Simulate a non-OOM CUDA kernel launch failure."""
        del args, kwargs
        raise RuntimeError("CUDA kernel launch failed")

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fail_probe)
    result = tune_particle_count(
        structure,
        _auto_settings(n_swarms=2, swarm_size=100),
        cache_dir=tmp_path,
    )
    assert result.provenance.source is TuningSource.FALLBACK
    assert result.provenance.fallback_reason is not None
    assert "CUDA kernel launch failed" in result.provenance.fallback_reason
    assert result.selected_particles == 200
    assert result.n_swarms == 2
    assert result.provenance.cache_key is not None
    assert not list(tmp_path.glob("*.json"))

    def fail_key(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Simulate a cache-key/backend resolution failure."""
        del args, kwargs
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(tuning_module, "_build_cache_key_payload", fail_key)
    key_fallback = tune_particle_count(
        structure,
        _auto_settings(n_swarms=2, swarm_size=100),
        cache_dir=tmp_path,
    )
    assert key_fallback.provenance.source is TuningSource.FALLBACK
    assert key_fallback.provenance.cache_key is None
    assert "backend unavailable" in (key_fallback.provenance.fallback_reason or "")


def test_tune_falls_back_when_a_probe_candidate_fails_non_oom(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate error stop becomes a clean fallback even if earlier points succeeded."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    earlier = _measurement(1000, 2500.0, step_time_seconds=0.0004)
    failed = CandidateMeasurement.failed(
        2000, "candidate probe failed: RuntimeError: kernel launch error"
    )
    monkeypatch.setattr(
        tuning_module,
        "probe_particle_throughput",
        lambda *args, **kwargs: _probe_result(
            (earlier, failed),
            stop_reason=ProbeStopReason.CANDIDATE_ERROR,
        ),
    )
    result = tune_particle_count(
        structure,
        _auto_settings(n_swarms=2, swarm_size=100),
        cache_dir=None,
    )
    assert result.provenance.source is TuningSource.FALLBACK
    assert result.selected_particles == 200
    assert result.n_swarms == 2
    assert result.provenance.fallback_reason is not None
    assert "kernel launch error" in result.provenance.fallback_reason
    assert result.stop_reason == "candidate_error"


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
            step_time_seconds=0.0004,
            predicted_iteration_seconds=0.0032,
            peak_memory_bytes=100,
        )
        return _probe_result(
            (measurement,),
            swarm_size=100,
            stop_reason=ProbeStopReason.COMPLETED,
            elapsed_seconds=0.05,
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
    assert second.predicted_throughput == pytest.approx(first.predicted_throughput)
    assert second.stop_reason == "completed"
    assert second.probe_triton_block_s == 128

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


def test_tune_hidden_n_swarms_changes_neither_key_nor_candidates_nor_selection(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing hidden manual n_swarms has no effect on auto cache key or selection."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[dict[str, Any]] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Record probe arguments and return a deterministic measurement."""
        del structure_arg
        probe_calls.append({"settings": settings_arg, **kwargs})
        measurement = _measurement(
            1000, 2500.0, step_time_seconds=0.0004, predicted_iteration_seconds=0.0032
        )
        return _probe_result((measurement,), swarm_size=100)

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    first_settings = _auto_settings(n_swarms=1, swarm_size=100)
    second_settings = _auto_settings(n_swarms=10, swarm_size=100)
    first = tune_particle_count(structure, first_settings, cache_dir=tmp_path)
    second = tune_particle_count(structure, second_settings, cache_dir=tmp_path)
    assert first.provenance.source is TuningSource.PROBE
    assert second.provenance.source is TuningSource.CACHE
    assert first.provenance.cache_key == second.provenance.cache_key
    assert first.selected_particles == second.selected_particles == 1000
    assert len(probe_calls) == 1
    assert "requested_n_swarms" not in probe_calls[0]
    assert probe_calls[0]["candidates"] is None

    fraction = tune_particle_count(
        structure,
        _auto_settings(n_swarms=3, swarm_size=100),
        cache_dir=None,
    )
    assert fraction.provenance.source is TuningSource.PROBE
    assert fraction.selected_particles == 1000

    payload = _build_cache_key_payload(
        structure,
        _auto_settings(n_swarms=1, swarm_size=100),
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        n_reflections=None,
        profile=False,
        step=1,
        learning_rate=None,
        probe_seconds=30.0,
        warmup_steps=DEFAULT_PROBE_WARMUP_STEPS,
        timed_steps=DEFAULT_PROBE_TIMED_STEPS,
        plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
        plateau_confirmations=DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
        min_candidates=DEFAULT_PROBE_MIN_CANDIDATES,
        min_timed_samples=DEFAULT_PROBE_MIN_SAMPLES,
        candidates=None,
    )
    other_payload = _build_cache_key_payload(
        structure,
        _auto_settings(n_swarms=42, swarm_size=100),
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        n_reflections=None,
        profile=False,
        step=1,
        learning_rate=None,
        probe_seconds=30.0,
        warmup_steps=DEFAULT_PROBE_WARMUP_STEPS,
        timed_steps=DEFAULT_PROBE_TIMED_STEPS,
        plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
        plateau_confirmations=DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
        min_candidates=DEFAULT_PROBE_MIN_CANDIDATES,
        min_timed_samples=DEFAULT_PROBE_MIN_SAMPLES,
        candidates=None,
    )
    assert payload == other_payload
    assert "n_swarms" not in payload
    assert "requested_n_swarms" not in payload


def test_tune_triton_and_backend_setting_changes_invalidate_particle_cache(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Triton/backend setting change produces a different particle cache key."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    base_settings = _auto_settings(swarm_size=100)
    base_payload = _build_cache_key_payload(
        structure,
        base_settings,
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        n_reflections=None,
        profile=False,
        step=1,
        learning_rate=None,
        probe_seconds=30.0,
        warmup_steps=DEFAULT_PROBE_WARMUP_STEPS,
        timed_steps=DEFAULT_PROBE_TIMED_STEPS,
        plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
        plateau_confirmations=DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
        min_candidates=DEFAULT_PROBE_MIN_CANDIDATES,
        min_timed_samples=DEFAULT_PROBE_MIN_SAMPLES,
        candidates=None,
    )
    base_key = payload_fingerprint(base_payload)
    variations = [
        {"triton_block_s": 64},
        {"triton_block_mode": "manual"},
        {"intensity_triton_blocks": "default"},
        {"allow_compile": True},
        {"compile_mode": "reduce-overhead"},
        {"geometry_backend": "reference"},
        {"intensities_backend": "reference"},
        {"backend": "fused", "allow_compile": True},
        {"swarm_size": 200},
    ]
    for overrides in variations:
        values: dict[str, Any] = {"swarm_size": 100}
        values.update(overrides)
        settings = _auto_settings(**values)
        payload = _build_cache_key_payload(
            structure,
            settings,
            device=torch.device("cuda:0"),
            dtype=torch.float32,
            n_reflections=None,
            profile=False,
            step=1,
            learning_rate=None,
            probe_seconds=30.0,
            warmup_steps=DEFAULT_PROBE_WARMUP_STEPS,
            timed_steps=DEFAULT_PROBE_TIMED_STEPS,
            plateau_gain_threshold=DEFAULT_PROBE_PLATEAU_GAIN,
            plateau_confirmations=DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
            min_candidates=DEFAULT_PROBE_MIN_CANDIDATES,
            min_timed_samples=DEFAULT_PROBE_MIN_SAMPLES,
            candidates=None,
        )
        assert payload_fingerprint(payload) != base_key, overrides


def test_cache_key_backend_metadata_ignores_process_disable_flags(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Process-local backend disable flags cannot change the particle cache key."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    monkeypatch.setattr(tuning_module, "triton_available", lambda: True)
    settings = _auto_settings(backend="auto", swarm_size=100)
    kwargs: dict[str, Any] = {
        "device": torch.device("cuda:0"),
        "dtype": torch.float32,
        "n_reflections": None,
        "profile": False,
        "step": 1,
        "learning_rate": None,
        "probe_seconds": 30.0,
        "warmup_steps": DEFAULT_PROBE_WARMUP_STEPS,
        "timed_steps": DEFAULT_PROBE_TIMED_STEPS,
        "plateau_gain_threshold": DEFAULT_PROBE_PLATEAU_GAIN,
        "plateau_confirmations": DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
        "min_candidates": DEFAULT_PROBE_MIN_CANDIDATES,
        "min_timed_samples": DEFAULT_PROBE_MIN_SAMPLES,
        "candidates": None,
    }
    reset_fused_state()
    try:
        clean = _build_cache_key_payload(structure, settings, **kwargs)
        mark_fused_disabled(BackendDomain.GEOMETRY)
        disabled = _build_cache_key_payload(structure, settings, **kwargs)
    finally:
        reset_fused_state()
    assert clean == disabled
    assert "fused_disabled" not in clean["backend"]


def test_estimate_and_run_paths_share_cache_key_across_input_directories(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same structure bytes from different temp/run directories share fingerprint and cache."""
    estimate_structure = _copied_famotidine(data_dir, tmp_path / "staging-a")
    run_structure = _copied_famotidine(data_dir, tmp_path / "runs" / "b" / "inputs")
    assert (
        estimate_structure.zmatrices[0].filename != run_structure.zmatrices[0].filename
    )
    assert _structure_fingerprint(estimate_structure) == _structure_fingerprint(
        run_structure
    )
    _fake_cuda_context(monkeypatch)
    probe_calls: list[int] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Count probes and return a deterministic measurement."""
        del structure_arg, settings_arg, kwargs
        probe_calls.append(len(probe_calls) + 1)
        measurement = _measurement(
            1000, 2500.0, step_time_seconds=0.0004, predicted_iteration_seconds=0.0032
        )
        return _probe_result((measurement,), swarm_size=100)

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    cache_dir = tmp_path / "tuning_cache"
    settings = _auto_settings(swarm_size=100)
    estimate = tune_particle_count(estimate_structure, settings, cache_dir=cache_dir)
    run = tune_particle_count(run_structure, settings, cache_dir=cache_dir)
    assert estimate.provenance.source is TuningSource.PROBE
    assert run.provenance.source is TuningSource.CACHE
    assert estimate.provenance.cache_key == run.provenance.cache_key
    assert run.selected_particles == estimate.selected_particles
    assert len(probe_calls) == 1
    assert len(list(cache_dir.glob("*.json"))) == 1


def test_tune_treats_corrupt_cache_entries_and_stale_selection_as_misses(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed, old-version, or inconsistent cache payloads are recomputed cleanly."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[int] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Count probe calls and return one deterministic measurement."""
        del structure_arg, settings_arg, kwargs
        probe_calls.append(len(probe_calls) + 1)
        measurement = _measurement(
            1000, 2500.0, step_time_seconds=0.0004, predicted_iteration_seconds=0.0032
        )
        return _probe_result((measurement,), swarm_size=100)

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    settings = _auto_settings()
    first = tune_particle_count(structure, settings, cache_dir=tmp_path)
    cache_file = next(tmp_path.glob("*.json"))
    cache_file.write_text("{not valid json", encoding="utf-8")
    recomputed = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert recomputed.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 2

    key = cache_file.stem
    cache = TuningCache(tmp_path)
    raw_payload = json.loads(cache_file.read_text(encoding="utf-8"))["payload"]
    old_payload = {**raw_payload, "payload_version": 2}
    cache.write(key, old_payload)
    old_version = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert old_version.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 3

    cache.write(
        key,
        {**raw_payload, "selected_candidate": 2000, "selected_particles": 2000},
    )
    inconsistent = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert inconsistent.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 4

    cache.write(
        key,
        {
            "layer": "particle_count_swarms",
            "payload_version": PARTICLE_CACHE_PAYLOAD_VERSION,
            "measurements": "not-a-list",
        },
    )
    payload_miss = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert payload_miss.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 5
    assert first.provenance.cache_key == key


def test_cache_key_payload_contains_documented_components(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache-key payload carries layer, versions, GPU, runtime, backend, Triton and digests."""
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
        probe_seconds=30.0,
        warmup_steps=1,
        timed_steps=3,
        plateau_gain_threshold=0.03,
        plateau_confirmations=2,
        min_candidates=4,
        min_timed_samples=3,
        candidates=None,
    )
    assert payload["layer"] == "particle_count_swarms"
    assert payload["payload_version"] == PARTICLE_CACHE_PAYLOAD_VERSION == 5
    assert payload["schema_version"] == 1
    assert payload["gallop_version"]
    assert payload["gpu"]["name"] == "Fake Test GPU"
    assert payload["gpu"]["compute_capability"] == "sm_75"
    assert payload["runtime"]["torch"] == torch.__version__
    assert payload["runtime"]["triton"]
    assert payload["backend"]["resolved_backend"] == "reference"
    assert payload["triton"]["triton_block_s"] == 128
    assert payload["triton"]["triton_block_mode"] == "auto"
    assert payload["triton"]["intensity_triton_blocks"] == "auto"
    assert payload["triton"]["allow_compile"] is False
    assert payload["triton"]["compile_mode"] == "default"
    assert payload["dtype"] == str(torch.float32)
    assert len(payload["structure_fingerprint"]) == 64
    assert len(payload["settings_fingerprint"]) == 64
    assert payload["swarm_size"] == 100
    assert "requested_particles" not in payload
    assert "requested_n_swarms" not in payload
    altered = _build_cache_key_payload(
        structure,
        _auto_settings(
            dw_annealing_enabled=True,
            dw_annealing_schedule="cosine",
            dw_annealing_start_boost=12.0,
            dw_annealing_end_boost=1.0,
        ),
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        n_reflections=16,
        profile=False,
        step=1,
        learning_rate=None,
        probe_seconds=30.0,
        warmup_steps=1,
        timed_steps=3,
        plateau_gain_threshold=0.03,
        plateau_confirmations=2,
        min_candidates=4,
        min_timed_samples=3,
        candidates=None,
    )
    assert altered["settings_fingerprint"] != payload["settings_fingerprint"]


def test_probe_repeats_run_alternating_passes_and_combine_samples(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated probe passes alternate order and combine all timed samples per candidate."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    monkeypatch.setattr(tuning_module, "_clear_cuda_cache", lambda: None)
    monkeypatch.setattr(
        tuning_module, "_cuda_free_memory", lambda device: 1_000_000_000
    )
    calls: list[int] = []
    samples_by_candidate = {1000: (0.010, 0.012, 0.011), 2000: (0.021, 0.020, 0.022)}

    def fake_measure(
        structure_arg: Any, settings_arg: Any, candidate: int, **kwargs: Any
    ) -> _CandidateProbeOutcome:
        """Record candidate ordering and return raw timed samples."""
        del structure_arg, settings_arg, kwargs
        calls.append(candidate)
        samples = samples_by_candidate[candidate]
        median_step = sorted(samples)[1]
        measurement = CandidateMeasurement(
            candidate=candidate,
            throughput=float(candidate) / median_step,
            step_time_seconds=median_step,
            predicted_iteration_seconds=median_step * 8,
            peak_memory_bytes=candidate * 10,
            sample_count=len(samples),
            step_time_mad_seconds=0.001,
            step_time_range_seconds=max(samples) - min(samples),
        )
        return _CandidateProbeOutcome(measurement, step_times_seconds=samples)

    monkeypatch.setattr(tuning_module, "_measure_real_candidate", fake_measure)
    result = probe_particle_throughput(
        structure,
        _auto_settings(),
        candidates=(1000, 2000),
        warmup_steps=1,
        timed_steps=3,
        probe_repeats=3,
        probe_seconds=30.0,
        min_candidates=2,
    )
    assert calls == [1000, 2000, 2000, 1000, 1000, 2000]
    assert result.stop_reason is ProbeStopReason.COMPLETED
    assert [item.candidate for item in result.measurements] == [1000, 2000]
    for item in result.measurements:
        assert item.sample_count == 9
        assert item.step_time_seconds == pytest.approx(
            statistics.median(samples_by_candidate[item.candidate] * 3)
        )
        assert item.throughput == pytest.approx(item.candidate / item.step_time_seconds)


def test_cache_key_changes_when_probe_repeats_change(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe repeat count is part of the cache-key policy."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    kwargs: dict[str, Any] = {
        "device": torch.device("cuda:0"),
        "dtype": torch.float32,
        "n_reflections": None,
        "profile": False,
        "step": 1,
        "learning_rate": None,
        "probe_seconds": 30.0,
        "warmup_steps": 1,
        "timed_steps": 3,
        "plateau_gain_threshold": DEFAULT_PROBE_PLATEAU_GAIN,
        "plateau_confirmations": DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
        "min_candidates": DEFAULT_PROBE_MIN_CANDIDATES,
        "min_timed_samples": DEFAULT_PROBE_MIN_SAMPLES,
        "candidates": None,
    }
    first = _build_cache_key_payload(
        structure, _auto_settings(), probe_repeats=1, **kwargs
    )
    second = _build_cache_key_payload(
        structure, _auto_settings(), probe_repeats=3, **kwargs
    )
    assert payload_fingerprint(first) != payload_fingerprint(second)


def test_measure_real_candidate_runs_real_cpu_step_path(data_dir: Path) -> None:
    """The measurement helper drives the real local step path with robust median timing."""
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
        timed_steps=3,
        deadline=None,
        memory_budget_bytes=None,
    )
    measurement = outcome.measurement
    assert measurement.succeeded is True
    assert measurement.candidate == 16
    assert measurement.step_time_seconds is not None
    assert measurement.step_time_seconds > 0.0
    assert measurement.throughput == pytest.approx(16.0 / measurement.step_time_seconds)
    assert measurement.predicted_iteration_seconds == pytest.approx(
        measurement.step_time_seconds * settings.n_LO_iters
    )
    assert measurement.sample_count == 3
    assert measurement.step_time_mad_seconds is not None
    assert measurement.step_time_mad_seconds >= 0.0
    assert measurement.step_time_range_seconds is not None
    assert measurement.step_time_range_seconds >= measurement.step_time_mad_seconds
    assert measurement.peak_memory_bytes is None
    assert math.isfinite(measurement.throughput)


def test_structure_fingerprint_is_stable_across_dof_and_input_paths(
    data_dir: Path, tmp_path: Path
) -> None:
    """Fingerprinting is content-only across DoF initialisation and input directories."""
    structure = Crystal(name="Famotidine_unresolved_dof", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    assert structure.total_degrees_of_freedom is None
    before = _structure_fingerprint(structure)
    structure.get_total_degrees_of_freedom(verbose=False)
    assert before == _structure_fingerprint(structure)

    first = _copied_famotidine(data_dir, tmp_path / "one")
    second = _copied_famotidine(data_dir, tmp_path / "two" / "nested")
    assert _structure_fingerprint(first) == _structure_fingerprint(second)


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
        timed_steps=3,
        deadline=None,
        memory_budget_bytes=None,
    )
    assert outcome.measurement.succeeded is True
    assert outcome.measurement.step_time_seconds is not None
    assert outcome.measurement.step_time_seconds > 0.0
    assert outcome.measurement.sample_count == 3


def test_measure_real_candidate_handles_oom_deadline_and_low_samples(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OOM, expired deadlines and low sample counts return failed measurements."""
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
        timed_steps=3,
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
        timed_steps=3,
        deadline=0.0,
        memory_budget_bytes=None,
    )
    assert budget_outcome.measurement.succeeded is False
    assert budget_outcome.measurement.failure_reason is not None
    assert "time budget" in budget_outcome.measurement.failure_reason

    low_sample = _measure_real_candidate(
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
    assert low_sample.measurement.succeeded is False
    assert low_sample.measurement.failure_reason is not None
    assert "insufficient timed samples" in low_sample.measurement.failure_reason

    def raise_runtime(*args: Any, **kwargs: Any) -> Any:
        """Simulate a non-OOM runtime failure."""
        del args, kwargs
        raise RuntimeError("kernel launch error")

    monkeypatch.setattr(tuning_module, "prepare_run", raise_runtime)
    runtime_outcome = _measure_real_candidate(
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
        timed_steps=3,
        deadline=None,
        memory_budget_bytes=None,
    )
    assert runtime_outcome.measurement.succeeded is False
    assert runtime_outcome.measurement.failure_reason is not None
    assert "kernel launch error" in runtime_outcome.measurement.failure_reason


def test_measure_real_candidate_supports_torsion_shadowing(data_dir: Path) -> None:
    """The real CPU step path builds shadow permutations from valid initial coordinates."""
    structure = _famotidine(data_dir)
    settings = _auto_settings(
        torsion_shadowing=True,
        Z_prime=1,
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
        timed_steps=3,
        deadline=None,
        memory_budget_bytes=None,
    )
    assert outcome.measurement.succeeded is True
    assert outcome.measurement.failure_reason is None
    assert outcome.measurement.sample_count == 3


def test_measure_real_candidate_supports_torsion_shadowing_with_z_prime(
    data_dir: Path,
) -> None:
    """Torsion shadowing with Z_prime > 1 builds shadow permutations for probe candidates."""
    structure = _famotidine(data_dir)
    settings = _auto_settings(
        torsion_shadowing=True,
        Z_prime=7,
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
        timed_steps=3,
        deadline=None,
        memory_budget_bytes=None,
    )
    assert outcome.measurement.succeeded is True
    assert outcome.measurement.failure_reason is None
    assert outcome.measurement.sample_count == 3


def test_measure_real_candidate_retains_prepare_and_warmup_peak_memory(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Memory budget checks the maximum peak across preparation, warm-up and timed steps."""
    structure = _famotidine(data_dir)
    settings = _auto_settings(n_LO_iters=4, n_cooldown=1, n_swarms=2, swarm_size=8)
    baseline = 1_000
    simulated: dict[str, int] = {"peak": baseline}

    monkeypatch.setattr(
        tuning_module, "_cuda_memory_allocated", lambda device: baseline
    )

    def reset_peak(device: torch.device) -> None:
        """Reset the simulated peak counter to the current baseline."""
        del device
        simulated["peak"] = baseline

    def current_peak(device: torch.device) -> int:
        """Return the simulated peak allocated bytes."""
        del device
        return simulated["peak"]

    def step_with_peak(prepared: Any, config: Any, step_index: int) -> None:
        """Simulate a high warm-up peak and a lower timed-step peak."""
        del prepared, config
        simulated["peak"] = max(simulated["peak"], 3_000 if step_index == 0 else 1_800)

    monkeypatch.setattr(tuning_module, "_reset_cuda_peak_memory_stats", reset_peak)
    monkeypatch.setattr(tuning_module, "_cuda_max_memory_allocated", current_peak)
    monkeypatch.setattr(tuning_module, "_run_optimisation_step", step_with_peak)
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
        timed_steps=3,
        deadline=None,
        memory_budget_bytes=1_500,
    )
    assert outcome.measurement.succeeded is False
    assert outcome.measurement.peak_memory_bytes == 2_000
    assert outcome.measurement.failure_reason is not None
    assert "memory budget" in outcome.measurement.failure_reason


def test_tune_cpu_and_probe_fallbacks_respect_auto_max_particles(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback populations cannot exceed a positive whole-swarm particle cap."""
    structure = _famotidine(data_dir)
    cpu = tune_particle_count(
        structure,
        _auto_settings(
            device="cpu",
            n_swarms=10,
            swarm_size=100,
            auto_max_particles=400,
        ),
        cache_dir=None,
    )
    assert cpu.provenance.source is TuningSource.FALLBACK
    assert cpu.selected_particles == 400
    assert cpu.n_swarms == 4
    assert cpu.selected_swarm_size == 100
    assert cpu.provenance.fallback_reason is not None
    assert "clamped" in cpu.provenance.fallback_reason

    _fake_cuda_context(monkeypatch)

    def fail_probe(*args: Any, **kwargs: Any) -> ParticleProbeResult:
        """Simulate a probe runtime failure after CUDA validation."""
        del args, kwargs
        raise RuntimeError("CUDA kernel launch failed")

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fail_probe)
    failed = tune_particle_count(
        structure,
        _auto_settings(n_swarms=10, swarm_size=100, auto_max_particles=400),
        cache_dir=None,
    )
    assert failed.provenance.source is TuningSource.FALLBACK
    assert failed.selected_particles == 400
    assert failed.n_swarms == 4
    assert failed.provenance.fallback_reason is not None
    assert "CUDA kernel launch failed" in failed.provenance.fallback_reason
    assert "clamped" in failed.provenance.fallback_reason


def test_tune_rejects_particle_cap_smaller_than_swarm_size(data_dir: Path) -> None:
    """A positive cap that cannot fit one whole swarm raises ValueError."""
    structure = _famotidine(data_dir)
    with pytest.raises(ValueError, match="at least swarm_size"):
        tune_particle_count(
            structure,
            _auto_settings(device="cpu", swarm_size=1000, auto_max_particles=500),
            cache_dir=None,
        )


@pytest.mark.parametrize(
    "stop_reason",
    [
        ProbeStopReason.TIME_BUDGET,
        ProbeStopReason.INSUFFICIENT_SAMPLES,
        ProbeStopReason.MEMORY_BUDGET,
        ProbeStopReason.OUT_OF_MEMORY,
    ],
)
def test_tune_does_not_cache_partial_probe_results(
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_reason: ProbeStopReason,
) -> None:
    """Time-budget and low-sample partial sweeps are not written to or reused from cache."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[int] = []
    measurement = _measurement(
        1000,
        2500.0,
        step_time_seconds=0.0004,
        predicted_iteration_seconds=0.0032,
    )

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Count probes and return a truncated probe result."""
        del structure_arg, settings_arg, kwargs
        probe_calls.append(len(probe_calls) + 1)
        return _probe_result((measurement,), swarm_size=100, stop_reason=stop_reason)

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    settings = _auto_settings()
    first = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert first.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 1
    assert not list(tmp_path.glob("*.json"))
    second = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert second.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 2


@pytest.mark.parametrize(
    "stop_reason",
    [
        ProbeStopReason.TIME_BUDGET,
        ProbeStopReason.INSUFFICIENT_SAMPLES,
        ProbeStopReason.MEMORY_BUDGET,
        ProbeStopReason.OUT_OF_MEMORY,
    ],
)
def test_tune_treats_partial_cache_entry_as_miss(
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_reason: ProbeStopReason,
) -> None:
    """A cached truncated-sweep entry is ignored and recomputed instead of reused."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[int] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Count probes and return a complete measurement."""
        del structure_arg, settings_arg, kwargs
        probe_calls.append(len(probe_calls) + 1)
        measurement = _measurement(
            1000,
            2500.0,
            step_time_seconds=0.0004,
            predicted_iteration_seconds=0.0032,
        )
        return _probe_result((measurement,), swarm_size=100)

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    settings = _auto_settings()
    first = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert first.provenance.source is TuningSource.PROBE
    cache_file = next(tmp_path.glob("*.json"))
    envelope = json.loads(cache_file.read_text(encoding="utf-8"))
    envelope["payload"]["stop_reason"] = stop_reason.value
    cache_file.write_text(json.dumps(envelope), encoding="utf-8")
    recomputed = tune_particle_count(structure, settings, cache_dir=tmp_path)
    assert recomputed.provenance.source is TuningSource.PROBE
    assert len(probe_calls) == 2


def test_tune_rejects_invalid_explicit_candidates_with_value_error(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid explicit candidate totals raise ValueError instead of becoming fallback."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    with pytest.raises(ValueError, match="multiples of swarm_size"):
        tune_particle_count(
            structure,
            _auto_settings(swarm_size=1000),
            candidates=(1500,),
            cache_dir=None,
        )


def test_tune_normalizes_explicit_candidates_before_cache_key(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Candidates filtered by the particle cap share the cache key of the bounded grid."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    probe_calls: list[tuple[int, ...] | None] = []

    def fake_probe(
        structure_arg: Any, settings_arg: Any, **kwargs: Any
    ) -> ParticleProbeResult:
        """Record explicit candidates and return one deterministic measurement."""
        del structure_arg, settings_arg
        probe_calls.append(kwargs.get("candidates"))
        measurement = _measurement(
            100, 2500.0, step_time_seconds=0.0004, predicted_iteration_seconds=0.0032
        )
        return _probe_result((measurement,), swarm_size=100)

    monkeypatch.setattr(tuning_module, "probe_particle_throughput", fake_probe)
    settings = _auto_settings(swarm_size=100, auto_max_particles=5_000)
    first = tune_particle_count(
        structure,
        settings,
        candidates=(100, 50_000),
        cache_dir=tmp_path,
    )
    assert first.provenance.source is TuningSource.PROBE
    assert probe_calls == [(100,)]
    second = tune_particle_count(
        structure,
        settings,
        candidates=(100,),
        cache_dir=tmp_path,
    )
    assert second.provenance.source is TuningSource.CACHE
    assert first.provenance.cache_key == second.provenance.cache_key
    assert len(probe_calls) == 1


@pytest.mark.parametrize(
    ("timed_steps", "min_timed_samples"),
    [(2, 3), (3, 2)],
)
def test_probe_rejects_inconsistent_timing_minimums(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    timed_steps: int,
    min_timed_samples: int,
) -> None:
    """Probe options enforce timed_steps >= min_timed_samples >= selection minimum."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    with pytest.raises(ValueError):
        probe_particle_throughput(
            structure,
            _auto_settings(),
            candidates=(100,),
            timed_steps=timed_steps,
            min_timed_samples=min_timed_samples,
        )
    with pytest.raises(ValueError):
        tune_particle_count(
            structure,
            _auto_settings(),
            timed_steps=timed_steps,
            min_timed_samples=min_timed_samples,
            cache_dir=None,
        )


def test_cache_key_changes_with_resolved_probe_kernel_config(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The particle cache key includes the resolved probe kernel block configuration."""
    structure = _famotidine(data_dir)
    _fake_cuda_context(monkeypatch)
    kwargs: dict[str, Any] = {
        "device": torch.device("cuda:0"),
        "dtype": torch.float32,
        "n_reflections": None,
        "profile": False,
        "step": 1,
        "learning_rate": None,
        "probe_seconds": 30.0,
        "warmup_steps": DEFAULT_PROBE_WARMUP_STEPS,
        "timed_steps": DEFAULT_PROBE_TIMED_STEPS,
        "plateau_gain_threshold": DEFAULT_PROBE_PLATEAU_GAIN,
        "plateau_confirmations": DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
        "min_candidates": DEFAULT_PROBE_MIN_CANDIDATES,
        "min_timed_samples": DEFAULT_PROBE_MIN_SAMPLES,
        "candidates": None,
    }
    settings = _auto_settings()
    monkeypatch.setattr(
        tuning_module,
        "_resolve_probe_triton_config",
        lambda settings_arg: (64, (32, 8, 64, 4), False),
    )
    first = _build_cache_key_payload(structure, settings, **kwargs)
    monkeypatch.setattr(
        tuning_module,
        "_resolve_probe_triton_config",
        lambda settings_arg: (128, (128, 16, 128, 8), True),
    )
    second = _build_cache_key_payload(structure, settings, **kwargs)
    assert first["probe_triton"] == {
        "triton_block_s": 64,
        "intensity_blocks": [32, 8, 64, 4],
        "fast_trig": False,
    }
    assert second["probe_triton"] == {
        "triton_block_s": 128,
        "intensity_blocks": [128, 16, 128, 8],
        "fast_trig": True,
    }
    assert payload_fingerprint(first) != payload_fingerprint(second)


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
        timed_steps=3,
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
    assert result.predicted_throughput == pytest.approx(
        result.selected_measurement.throughput
    )
