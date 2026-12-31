"""Tests for plateau selection, swarm rounding and iteration-time prediction."""

from __future__ import annotations

from typing import Literal, cast

import pytest

from gallop.tuning import (
    MIN_SELECTION_SAMPLES,
    SELECTION_ALGORITHM_VERSION,
    CandidateMeasurement,
    derive_swarm_count,
    predict_iteration_seconds,
    round_particles_to_swarm_size_multiple,
    select_plateau_candidate,
)


def _success(candidate: int, throughput: float) -> CandidateMeasurement:
    """Build a successful candidate measurement for selection tests."""
    return CandidateMeasurement(candidate=candidate, throughput=throughput)


def test_plateau_selects_smallest_candidate_within_default_tolerance() -> None:
    """The smallest candidate within 5% of peak throughput wins from unsorted input."""
    measurements = [
        _success(1000, 2500.0),
        _success(2000, 3000.0),
        _success(4000, 3100.0),
        _success(8000, 3200.0),
        _success(16000, 350.0),
    ]
    selected = select_plateau_candidate(measurements)
    assert selected is not None
    assert selected.candidate == 4000


def test_plateau_tolerance_is_configurable() -> None:
    """Tighter and looser tolerances move the selected plateau candidate."""
    measurements = [
        _success(1000, 2500.0),
        _success(2000, 3000.0),
        _success(4000, 3100.0),
        _success(8000, 3200.0),
    ]
    loose = select_plateau_candidate(measurements, tolerance=0.10)
    exact = select_plateau_candidate(measurements, tolerance=0.0)
    broad = select_plateau_candidate(measurements, tolerance=1.0)
    assert loose is not None and loose.candidate == 2000
    assert exact is not None and exact.candidate == 8000
    assert broad is not None and broad.candidate == 1000


def test_plateau_ignores_failed_candidates() -> None:
    """Failed candidates are ignored even when they record high throughput."""
    failed = CandidateMeasurement(
        candidate=500,
        throughput=9999.0,
        succeeded=False,
        failure_reason="device memory exhausted",
    )
    measurements = [failed, _success(2000, 1000.0), _success(4000, 1050.0)]
    selected = select_plateau_candidate(measurements)
    assert selected is not None
    assert selected.candidate == 2000


def test_plateau_returns_none_for_empty_or_all_failed_inputs() -> None:
    """Empty and all-failed candidate sets have no plateau selection."""
    assert select_plateau_candidate([]) is None
    failed = [
        CandidateMeasurement.failed(1000, "out of memory"),
        CandidateMeasurement.failed(2000, "launch timeout"),
    ]
    assert select_plateau_candidate(failed) is None


def test_plateau_includes_candidate_exactly_at_tolerance_boundary() -> None:
    """A candidate exactly at the tolerance threshold qualifies and is selected."""
    measurements = [_success(1000, 950.0), _success(2000, 1000.0)]
    selected = select_plateau_candidate(measurements, tolerance=0.05)
    assert selected is not None
    assert selected.candidate == 1000


def test_plateau_ignores_low_sample_successful_candidates() -> None:
    """Successful measurements with fewer than the minimum timed samples cannot win."""
    assert MIN_SELECTION_SAMPLES == 3
    low_sample_high = CandidateMeasurement(
        candidate=1000,
        throughput=5000.0,
        sample_count=2,
        succeeded=True,
    )
    eligible = CandidateMeasurement(
        candidate=4000,
        throughput=1000.0,
        sample_count=3,
        succeeded=True,
    )
    selected = select_plateau_candidate([low_sample_high, eligible])
    assert selected is eligible
    assert select_plateau_candidate([low_sample_high]) is None
    assert SELECTION_ALGORITHM_VERSION


def test_plateau_duplicate_candidate_prefers_higher_throughput() -> None:
    """Repeated measurements of the same candidate keep the higher-throughput one."""
    measurements = [
        _success(2000, 1000.0),
        _success(2000, 1050.0),
        _success(4000, 1100.0),
    ]
    selected = select_plateau_candidate(measurements, tolerance=0.05)
    assert selected is not None
    assert selected.candidate == 2000
    assert selected.throughput == 1050.0


@pytest.mark.parametrize(
    "tolerance", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")]
)
def test_plateau_rejects_invalid_tolerance(tolerance: float) -> None:
    """Tolerances outside the closed interval [0, 1] or non-finite are rejected."""
    with pytest.raises(ValueError, match="tolerance"):
        select_plateau_candidate([_success(1000, 1000.0)], tolerance=tolerance)


@pytest.mark.parametrize(
    ("requested", "swarm_size", "rounding", "expected"),
    [
        (10234, 1000, "nearest", 10000),
        (10500, 1000, "nearest", 11000),
        (1, 1000, "nearest", 1000),
        (1499, 1000, "nearest", 1000),
        (11234, 1000, "down", 11000),
        (1, 1000, "down", 1000),
        (11000, 1000, "down", 11000),
        (11001, 1000, "up", 12000),
        (11000, 1000, "up", 11000),
        (1, 1000, "up", 1000),
        (19999, 1000, "up", 20000),
    ],
)
def test_round_particles_to_swarm_size_multiple(
    requested: int, swarm_size: int, rounding: str, expected: int
) -> None:
    """Rounding keeps particles per swarm fixed and resolves a whole-swarm total."""
    resolved = round_particles_to_swarm_size_multiple(
        requested,
        swarm_size,
        rounding=cast(Literal["nearest", "down", "up"], rounding),
    )
    assert resolved == expected
    assert resolved % swarm_size == 0
    assert resolved >= swarm_size
    assert derive_swarm_count(resolved, swarm_size) == expected // swarm_size


@pytest.mark.parametrize(
    ("requested", "swarm_size"),
    [(0, 1000), (-5, 1000), (1000, 0), (1000, -2)],
)
def test_round_particles_rejects_non_positive_counts(
    requested: int, swarm_size: int
) -> None:
    """Requested particle counts and fixed swarm sizes must both be positive."""
    with pytest.raises(ValueError):
        round_particles_to_swarm_size_multiple(requested, swarm_size)


def test_round_particles_rejects_unknown_rounding_mode() -> None:
    """An unsupported rounding mode raises ValueError."""
    invalid = cast(Literal["nearest", "down", "up"], "floor")
    with pytest.raises(ValueError, match="rounding"):
        round_particles_to_swarm_size_multiple(1000, 1000, rounding=invalid)


def test_derive_swarm_count_rejects_non_multiples() -> None:
    """Swarm derivation validates positive counts and exact swarm multiples."""
    assert derive_swarm_count(20000, 1000) == 20
    with pytest.raises(ValueError, match="multiple of swarm_size"):
        derive_swarm_count(20500, 1000)
    with pytest.raises(ValueError):
        derive_swarm_count(0, 1000)
    with pytest.raises(ValueError):
        derive_swarm_count(2000, 0)


def test_predict_iteration_seconds_composes_step_and_overhead_terms() -> None:
    """Full-iteration time is local steps plus PSO and host overhead."""
    predicted = predict_iteration_seconds(
        0.001,
        500,
        pso_overhead_seconds=0.25,
        host_overhead_seconds=0.05,
    )
    assert predicted == pytest.approx(0.8)


def test_predict_iteration_seconds_defaults_overheads_to_zero() -> None:
    """Omitting both overheads returns only the local-step contribution."""
    assert predict_iteration_seconds(0.002, 250) == pytest.approx(0.5)
    assert predict_iteration_seconds(
        0.002,
        250,
        pso_overhead_seconds=0.0,
        host_overhead_seconds=0.0,
    ) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("local_step", "n_iterations", "pso_overhead", "host_overhead"),
    [
        (0.0, 500, 0.0, 0.0),
        (-0.001, 500, 0.0, 0.0),
        (float("nan"), 500, 0.0, 0.0),
        (float("inf"), 500, 0.0, 0.0),
        (0.001, 0, 0.0, 0.0),
        (0.001, -1, 0.0, 0.0),
        (0.001, 500, -0.01, 0.0),
        (0.001, 500, 0.0, -0.01),
        (0.001, 500, float("nan"), 0.0),
        (0.001, 500, 0.0, float("inf")),
    ],
)
def test_predict_iteration_seconds_rejects_invalid_inputs(
    local_step: float,
    n_iterations: int,
    pso_overhead: float,
    host_overhead: float,
) -> None:
    """Non-positive steps or iteration counts and invalid overheads are rejected."""
    with pytest.raises(ValueError):
        predict_iteration_seconds(
            local_step,
            n_iterations,
            pso_overhead_seconds=pso_overhead,
            host_overhead_seconds=host_overhead,
        )
