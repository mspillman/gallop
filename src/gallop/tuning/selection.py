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


def select_plateau_candidate(
    measurements: Sequence[CandidateMeasurement],
    *,
    tolerance: float = DEFAULT_PLATEAU_TOLERANCE,
) -> CandidateMeasurement | None:
    """Choose the smallest successful candidate within tolerance of peak throughput.

    Failed candidates are ignored. A successful candidate qualifies when its
    throughput is at least ``(1 - tolerance)`` times the maximum throughput
    among successful candidates; the qualifying candidate with the smallest
    candidate value wins, preferring the higher throughput if the same
    candidate value appears more than once.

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
    successful = [measurement for measurement in measurements if measurement.succeeded]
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


def round_particles_to_swarm_multiple(
    requested_particles: int,
    n_swarms: int,
    *,
    rounding: Literal["nearest", "down", "up"] = "nearest",
) -> int:
    """Round a total particle count to a positive multiple of fixed ``n_swarms``.

    The number of swarms is kept fixed and the result is always at least
    ``n_swarms`` so every swarm receives at least one particle. ``nearest``
    rounds exact half-way cases up, ``down`` floors and clamps to one particle
    per swarm, and ``up`` ceils.

    Args:
        requested_particles: Requested total particle count; must be positive.
        n_swarms: Fixed number of PSO swarms; must be positive.
        rounding: Which positive multiple to choose: ``"nearest"``,
            ``"down"`` or ``"up"``.

    Returns:
        Total particle count that is a positive multiple of ``n_swarms``.

    Raises:
        ValueError: If either count is not positive or ``rounding`` is not a
            supported mode.
    """
    if requested_particles <= 0:
        raise ValueError("requested_particles must be a positive integer")
    if n_swarms <= 0:
        raise ValueError("n_swarms must be a positive integer")
    quotient, remainder = divmod(requested_particles, n_swarms)
    if rounding == "down":
        swarm_multiple = max(1, quotient)
    elif rounding == "up":
        swarm_multiple = quotient + (1 if remainder else 0)
    elif rounding == "nearest":
        swarm_multiple = quotient + (1 if remainder * 2 >= n_swarms else 0)
        swarm_multiple = max(1, swarm_multiple)
    else:
        raise ValueError("rounding must be 'nearest', 'down' or 'up'")
    return swarm_multiple * n_swarms


def predict_iteration_seconds(
    local_step_seconds: float,
    n_local_iterations: int,
    *,
    pso_overhead_seconds: float = 0.0,
    host_overhead_seconds: float = 0.0,
) -> float:
    """Predict full-iteration time from local-step timing and overhead inputs.

    Implements ``n_local_iterations * local_step_seconds +
    pso_overhead_seconds + host_overhead_seconds``.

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
