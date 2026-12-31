"""Tests for shared tuning measurement, provenance and result records."""

from __future__ import annotations

from typing import Any

import pytest

from gallop.tuning import (
    CandidateMeasurement,
    ParticleTuningResult,
    TritonBlockTuningResult,
    TuningProvenance,
    TuningSource,
)


def test_successful_candidate_measurement_records_timings_and_memory() -> None:
    """A successful measurement stores throughput, timing, dispersion and memory."""
    measurement = CandidateMeasurement(
        candidate=20000,
        throughput=3080.0,
        step_time_seconds=0.000325,
        predicted_iteration_seconds=0.41,
        peak_memory_bytes=512_000_000,
        sample_count=15,
        step_time_mad_seconds=0.00001,
        step_time_range_seconds=0.00004,
    )
    assert measurement.succeeded is True
    assert measurement.failure_reason is None
    assert measurement.predicted_iteration_seconds == 0.41
    assert measurement.sample_count == 15
    assert measurement.step_time_mad_seconds == 0.00001
    assert measurement.step_time_range_seconds == 0.00004


def test_failed_candidate_factory_records_reason_and_peak_memory() -> None:
    """The failed helper builds an unsuccessful measurement with its reason."""
    measurement = CandidateMeasurement.failed(
        40000, "CUDA out of memory", peak_memory_bytes=1_500_000_000
    )
    assert measurement.candidate == 40000
    assert measurement.throughput == 0.0
    assert measurement.succeeded is False
    assert measurement.failure_reason == "CUDA out of memory"
    assert measurement.peak_memory_bytes == 1_500_000_000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate": 0, "throughput": 1.0},
        {"candidate": 1000, "throughput": 0.0},
        {"candidate": 1000, "throughput": float("nan")},
        {"candidate": 1000, "throughput": 1.0, "failure_reason": "unexpected"},
        {
            "candidate": 1000,
            "throughput": 0.0,
            "succeeded": False,
            "failure_reason": "",
        },
        {"candidate": 1000, "throughput": 1.0, "step_time_seconds": 0.0},
        {"candidate": 1000, "throughput": 1.0, "predicted_iteration_seconds": -1.0},
        {"candidate": 1000, "throughput": 1.0, "peak_memory_bytes": -1},
        {"candidate": 1000, "throughput": 1.0, "sample_count": 0},
        {"candidate": 1000, "throughput": 1.0, "sample_count": True},
        {"candidate": 1000, "throughput": 1.0, "step_time_mad_seconds": -0.1},
        {"candidate": 1000, "throughput": 1.0, "step_time_range_seconds": float("nan")},
    ],
)
def test_candidate_measurement_rejects_invalid_fields(
    kwargs: dict[str, Any],
) -> None:
    """Invalid candidate values, timings or failure invariants raise ValueError."""
    with pytest.raises(ValueError):
        CandidateMeasurement(**kwargs)


def test_tuning_provenance_tracks_source_cache_and_fallback() -> None:
    """Provenance records cache key, age and fallback reason on fallback results."""
    cache_provenance = TuningProvenance(
        source=TuningSource.CACHE,
        cache_key="a" * 64,
        cache_age_seconds=42.5,
        requested_mode="auto_throughput",
    )
    assert cache_provenance.source is TuningSource.CACHE
    assert cache_provenance.cache_age_seconds == 42.5
    with pytest.raises(ValueError, match="fallback_reason"):
        TuningProvenance(source=TuningSource.FALLBACK)
    with pytest.raises(ValueError, match="cache_age_seconds"):
        TuningProvenance(source=TuningSource.CACHE, cache_age_seconds=-1.0)


def test_particle_tuning_result_validates_swarm_population_consistency() -> None:
    """Particle results enforce positive counts and fixed-swarm-size consistency."""
    measurement = CandidateMeasurement(candidate=20000, throughput=3000.0)
    provenance = TuningProvenance(source=TuningSource.PROBE)
    result = ParticleTuningResult(
        selected_particles=20000,
        provenance=provenance,
        selected_measurement=measurement,
        measurements=(measurement,),
        predicted_iteration_seconds=0.5,
        predicted_throughput=4000.0,
        peak_memory_bytes=100_000_000,
        n_swarms=20,
        selected_swarm_size=1000,
    )
    assert result.selected_particles == 20000
    assert result.selected_swarm_size == 1000
    assert result.n_swarms == 20
    detailed = ParticleTuningResult(
        selected_particles=20000,
        provenance=provenance,
        selected_measurement=measurement,
        measurements=(measurement,),
        predicted_iteration_seconds=0.5,
        predicted_throughput=3000.0,
        peak_memory_bytes=100_000_000,
        n_swarms=20,
        selected_swarm_size=1000,
        stop_reason="plateau",
        probe_elapsed_seconds=1.25,
        probe_triton_block_s=128,
        probe_intensity_blocks=(128, 16, 128, 8),
        probe_fast_trig=True,
    )
    assert detailed.stop_reason == "plateau"
    assert detailed.probe_elapsed_seconds == 1.25
    assert detailed.probe_triton_block_s == 128
    assert detailed.probe_intensity_blocks == (128, 16, 128, 8)
    assert detailed.probe_fast_trig is True
    with pytest.raises(ValueError, match="multiple of n_swarms"):
        ParticleTuningResult(
            selected_particles=2005,
            provenance=provenance,
            n_swarms=10,
        )
    with pytest.raises(ValueError, match="selected_swarm_size"):
        ParticleTuningResult(
            selected_particles=2000,
            provenance=provenance,
            n_swarms=10,
            selected_swarm_size=100,
        )
    with pytest.raises(ValueError):
        ParticleTuningResult(selected_particles=0, provenance=provenance)
    with pytest.raises(ValueError, match="stop_reason"):
        ParticleTuningResult(
            selected_particles=20000,
            provenance=provenance,
            stop_reason="",
        )
    with pytest.raises(ValueError, match="probe_elapsed_seconds"):
        ParticleTuningResult(
            selected_particles=20000,
            provenance=provenance,
            probe_elapsed_seconds=-1.0,
        )
    with pytest.raises(ValueError, match="probe_triton_block_s"):
        ParticleTuningResult(
            selected_particles=20000,
            provenance=provenance,
            probe_triton_block_s=0,
        )
    with pytest.raises(ValueError, match="probe_intensity_blocks"):
        ParticleTuningResult(
            selected_particles=20000,
            provenance=provenance,
            probe_intensity_blocks=(128, 16, 128),
        )


def test_triton_block_result_copies_mapping_and_validates_sizes() -> None:
    """Triton results copy caller mappings and reject invalid block sizes."""
    provenance = TuningProvenance(source=TuningSource.DEFAULT)
    source_sizes = {"BLOCK_S_FB": 128, "BLOCK_R_FB": 64}
    result = TritonBlockTuningResult(
        block_sizes=source_sizes,
        provenance=provenance,
        kernel="intensities_fallback",
        selected_candidate=128,
        predicted_step_seconds=0.001,
        predicted_iteration_seconds=0.6,
        predicted_throughput=1_000_000.0,
    )
    source_sizes["BLOCK_S_FB"] = 32
    assert result.block_sizes == {"BLOCK_S_FB": 128, "BLOCK_R_FB": 64}
    with pytest.raises(ValueError, match="at least one"):
        TritonBlockTuningResult(block_sizes={}, provenance=provenance)
    with pytest.raises(ValueError, match="positive integer"):
        TritonBlockTuningResult(block_sizes={"BLOCK_S_FB": 0}, provenance=provenance)
    with pytest.raises(ValueError, match="positive integer"):
        TritonBlockTuningResult(block_sizes={"BLOCK_S_FB": True}, provenance=provenance)
    with pytest.raises(ValueError, match="selected_candidate"):
        TritonBlockTuningResult(
            block_sizes={"BLOCK_S_FB": 128},
            provenance=provenance,
            selected_candidate=0,
        )
