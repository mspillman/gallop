"""Pure candidate selection, population rounding and timing prediction helpers.

These helpers contain no device probing, caching or I/O so they can be tested
on CPU and shared by particle-count and Triton block-size tuning callers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from gallop.tuning.results import CandidateMeasurement

DEFAULT_PLATEAU_TOLERANCE = 0.05
SELECTION_ALGORITHM_VERSION = "smallest-within-tolerance-v1"
MIN_SELECTION_SAMPLES = 3


def select_plateau_candidate(
    measurements: Sequence[CandidateMeasurement],
    *,
    tolerance: float = DEFAULT_PLATEAU_TOLERANCE,
) -> CandidateMeasurement | None:
    """Choose the smallest successful candidate within tolerance of peak throughput.

    Failed candidates and successful candidates measured with fewer than
    :data:`MIN_SELECTION_SAMPLES` timed samples are ignored. A successful
    candidate qualifies when its throughput is at least ``(1 - tolerance)``
    times the maximum throughput among eligible successful candidates; the
    qualifying candidate with the smallest candidate value wins, preferring the
    higher throughput if the same candidate value appears more than once.

    Args:
        measurements: Candidate measurements in any order.
        tolerance: Fractional throughput tolerance in the closed interval
            ``[0, 1]``; defaults to 5% (``0.05``).

    Returns:
        The smallest qualifying successful measurement, or None when the input
        is empty or contains only failed measurements.

    Raises:
        ValueError: If ``tolerance`` is not finite or lies outside ``[0, 1]``.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0 or tolerance > 1.0:
        raise ValueError("tolerance must be a finite number between 0 and 1")
    successful = [
        measurement
        for measurement in measurements
        if measurement.succeeded
        and (
            measurement.sample_count is None
            or measurement.sample_count >= MIN_SELECTION_SAMPLES
        )
    ]
    if not successful:
        return None
    maximum = max(measurement.throughput for measurement in successful)
    threshold = maximum * (1.0 - tolerance)
    qualifying = [
        measurement for measurement in successful if measurement.throughput >= threshold
    ]
    return min(
        qualifying,
        key=lambda measurement: (measurement.candidate, -measurement.throughput),
    )


def round_particles_to_swarm_size_multiple(
    requested_particles: int,
    swarm_size: int,
    *,
    rounding: Literal["nearest", "down", "up"] = "nearest",
) -> int:
    """Round a total particle count to a positive multiple of fixed ``swarm_size``.

    Particles per swarm are kept fixed and the result is always at least
    ``swarm_size`` so at least one swarm is present. ``nearest`` rounds exact
    half-way cases up, ``down`` floors and clamps to one swarm, and ``up``
    ceils.

    Args:
        requested_particles: Requested total particle count; must be positive.
        swarm_size: Fixed particles per PSO swarm; must be positive.
        rounding: Which positive multiple to choose: ``"nearest"``,
            ``"down"`` or ``"up"``.

    Returns:
        Total particle count that is a positive multiple of ``swarm_size``.

    Raises:
        ValueError: If either count is not positive or ``rounding`` is not a
            supported mode.
    """
    if requested_particles <= 0:
        raise ValueError("requested_particles must be a positive integer")
    if swarm_size <= 0:
        raise ValueError("swarm_size must be a positive integer")
    quotient, remainder = divmod(requested_particles, swarm_size)
    if rounding == "down":
        swarm_count = max(1, quotient)
    elif rounding == "up":
        swarm_count = quotient + (1 if remainder else 0)
    elif rounding == "nearest":
        swarm_count = quotient + (1 if remainder * 2 >= swarm_size else 0)
        swarm_count = max(1, swarm_count)
    else:
        raise ValueError("rounding must be 'nearest', 'down' or 'up'")
    return swarm_count * swarm_size


def derive_swarm_count(selected_particles: int, swarm_size: int) -> int:
    """Return the resolved number of swarms for a fixed-``swarm_size`` population.

    Args:
        selected_particles: Selected total particle count; must be positive.
        swarm_size: Fixed particles per PSO swarm; must be positive.

    Returns:
        Number of whole swarms represented by ``selected_particles``.

    Raises:
        ValueError: If either count is not positive or ``selected_particles``
            is not a positive multiple of ``swarm_size``.
    """
    if selected_particles <= 0:
        raise ValueError("selected_particles must be a positive integer")
    if swarm_size <= 0:
        raise ValueError("swarm_size must be a positive integer")
    if selected_particles % swarm_size != 0:
        raise ValueError("selected_particles must be a positive multiple of swarm_size")
    return selected_particles // swarm_size


def predict_iteration_seconds(
    local_step_seconds: float,
    n_local_iterations: int,
    *,
    pso_overhead_seconds: float = 0.0,
    host_overhead_seconds: float = 0.0,
) -> float:
    """Predict local-optimisation-phase time from local-step timing and overheads.

    Implements ``n_local_iterations * local_step_seconds +
    pso_overhead_seconds + host_overhead_seconds``. Particle-throughput tuning
    calls this with overheads left at zero because PSO overhead is negligible
    for the per-local-step objective.

    Args:
        local_step_seconds: Measured duration of one local-optimiser step for
            the candidate particle count; must be finite and positive.
        n_local_iterations: Number of local-optimiser steps per iteration;
            must be positive.
        pso_overhead_seconds: Measured PSO update overhead per iteration;
            must be finite and non-negative.
        host_overhead_seconds: Measured host/bookkeeping overhead per
            iteration; must be finite and non-negative.

    Returns:
        Predicted full-iteration wall-clock duration in seconds.

    Raises:
        ValueError: If a timing value is non-finite or negative, or if
            ``n_local_iterations`` is not positive.
    """
    if not math.isfinite(local_step_seconds) or local_step_seconds <= 0.0:
        raise ValueError("local_step_seconds must be positive and finite")
    if n_local_iterations <= 0:
        raise ValueError("n_local_iterations must be a positive integer")
    if not math.isfinite(pso_overhead_seconds) or pso_overhead_seconds < 0.0:
        raise ValueError("pso_overhead_seconds must be non-negative and finite")
    if not math.isfinite(host_overhead_seconds) or host_overhead_seconds < 0.0:
        raise ValueError("host_overhead_seconds must be non-negative and finite")
    return (
        n_local_iterations * local_step_seconds
        + pso_overhead_seconds
        + host_overhead_seconds
    )
