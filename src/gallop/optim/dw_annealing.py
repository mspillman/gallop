"""Global additive Debye-Waller annealing schedule for outer GALLOP iterations.

The schedule applies one additive boost (in Å²) uniformly to every atom on top
of the input Debye-Waller factors. It is deliberately independent of learned or
per-atom Debye-Waller models; the local optimiser receives the effective boost
for one outer iteration at a time.
"""

from __future__ import annotations

import math

from gallop.core.scattering import DW_ANNEALING_MAX_BOOST

__all__ = [
    "DW_ANNEALING_MAX_BOOST",
    "DW_ANNEALING_SCHEDULES",
    "dw_annealing_boost",
    "dw_annealing_progress",
]

DW_ANNEALING_SCHEDULES: tuple[str, ...] = ("linear", "cosine")


def _validate_boost_value(name: str, value: float) -> None:
    """Reject non-finite, negative or excessive additive DW boost values."""
    if not math.isfinite(value) or value < 0.0 or value > DW_ANNEALING_MAX_BOOST:
        raise ValueError(
            f"{name} must be finite and between 0 and {DW_ANNEALING_MAX_BOOST:g} Å²"
        )


def dw_annealing_progress(iteration: int, n_iterations: int) -> float:
    """Return the normalised schedule progress for an outer GALLOP iteration.

    Args:
        iteration: Zero-based outer iteration index.
        n_iterations: Total number of outer iterations in the independent run.

    Returns:
        Progress in ``[0, 1]``; a single-iteration run starts at progress 0.

    Raises:
        ValueError: If the iteration is outside the run or the iteration count
            is not positive.
    """
    if n_iterations < 1:
        raise ValueError("n_iterations must be at least 1")
    if iteration < 0 or iteration >= n_iterations:
        raise ValueError(
            f"iteration must be between 0 and {n_iterations - 1}, got {iteration}"
        )
    if n_iterations == 1:
        return 0.0
    return float(iteration) / float(n_iterations - 1)


def dw_annealing_boost(
    *,
    start_boost: float,
    end_boost: float,
    schedule: str,
    iteration: int,
    n_iterations: int,
) -> float:
    """Return the effective global additive Debye-Waller boost for one iteration.

    Args:
        start_boost: Additive boost in Å² used at outer iteration zero.
        end_boost: Additive boost in Å² used at the final outer iteration.
        schedule: Annealing curve name, either ``"linear"`` or ``"cosine"``.
        iteration: Zero-based outer iteration index within the independent run.
        n_iterations: Total number of outer iterations in the independent run.

    Returns:
        Effective additive global DW boost in Å² for the requested iteration.

    Raises:
        ValueError: If the schedule is unknown, the boost bounds are invalid,
            or the iteration/count pair is invalid.
    """
    _validate_boost_value("start_boost", start_boost)
    _validate_boost_value("end_boost", end_boost)
    if end_boost > start_boost:
        raise ValueError("end_boost must not exceed start_boost")
    normalised_schedule = schedule.strip().lower()
    if normalised_schedule not in DW_ANNEALING_SCHEDULES:
        raise ValueError(
            "schedule must be one of: " + ", ".join(DW_ANNEALING_SCHEDULES)
        )
    progress = dw_annealing_progress(iteration, n_iterations)
    if progress == 0.0:
        return float(start_boost)
    if progress == 1.0:
        return float(end_boost)
    if normalised_schedule == "linear":
        return float(start_boost + (end_boost - start_boost) * progress)
    cosine_weight = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end_boost + (start_boost - end_boost) * cosine_weight)
