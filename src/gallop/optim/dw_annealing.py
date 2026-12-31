"""Global additive Debye-Waller annealing schedule for outer GALLOP iterations.

The schedule is configured in Gaussian positional-error units ``sigma`` (Å).
An additive global boost ``B`` (Å²) relates to ``sigma`` through the paper
relation ``D = exp(-8*pi^2*sigma^2*sin^2(theta)/lambda^2)``, so
``B = 8*pi^2*sigma^2``. The local optimiser receives the effective additive
boost for one outer iteration at a time; the input Debye-Waller factors are
left unchanged.
"""

from __future__ import annotations

import math

from gallop.core.scattering import DW_ANNEALING_MAX_BOOST

__all__ = [
    "DW_ANNEALING_MAX_BOOST",
    "DW_ANNEALING_MAX_SIGMA",
    "DW_ANNEALING_SCHEDULES",
    "dw_annealing_progress",
    "dw_annealing_sigma",
    "dw_boost_from_sigma",
    "sigma_from_dw_boost",
]

DW_ANNEALING_SCHEDULES: tuple[str, ...] = ("linear", "cosine")
_SIGMA_TO_BOOST_FACTOR: float = 8.0 * math.pi**2
DW_ANNEALING_MAX_SIGMA: float = math.sqrt(
    DW_ANNEALING_MAX_BOOST / _SIGMA_TO_BOOST_FACTOR
)


def _validate_finite_non_negative(name: str, value: float) -> None:
    """Reject non-finite or negative numeric inputs."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_schedule(schedule: str) -> str:
    """Return the normalised schedule name or reject unsupported curves."""
    normalised_schedule = schedule.strip().lower()
    if normalised_schedule not in DW_ANNEALING_SCHEDULES:
        raise ValueError(
            "schedule must be one of: " + ", ".join(DW_ANNEALING_SCHEDULES)
        )
    return normalised_schedule


def _validate_sigma_value(name: str, value: float) -> None:
    """Reject non-finite, negative or excessive Gaussian sigma values."""
    _validate_finite_non_negative(name, value)
    if value > DW_ANNEALING_MAX_SIGMA:
        raise ValueError(
            f"{name} must be finite and between 0 and {DW_ANNEALING_MAX_SIGMA:.6g} Å"
        )


def dw_boost_from_sigma(sigma: float) -> float:
    """Convert a per-axis Gaussian RMS positional error to an additive DW boost.

    Args:
        sigma: Per-axis Gaussian RMS positional error in Å.

    Returns:
        Equivalent global additive Debye-Waller boost in Å².

    Raises:
        ValueError: If ``sigma`` is non-finite or negative.
    """
    _validate_finite_non_negative("sigma", sigma)
    return float(_SIGMA_TO_BOOST_FACTOR * sigma * sigma)


def sigma_from_dw_boost(boost: float) -> float:
    """Convert an additive Debye-Waller boost to a Gaussian positional error.

    Args:
        boost: Global additive Debye-Waller boost in Å².

    Returns:
        Equivalent per-axis Gaussian RMS positional error in Å.

    Raises:
        ValueError: If ``boost`` is non-finite or negative.
    """
    _validate_finite_non_negative("boost", boost)
    return float(math.sqrt(boost / _SIGMA_TO_BOOST_FACTOR))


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


def dw_annealing_sigma(
    *,
    start_sigma: float,
    end_sigma: float,
    schedule: str,
    iteration: int,
    n_iterations: int,
) -> float:
    """Return the effective global Gaussian positional error for one iteration.

    Args:
        start_sigma: Per-axis Gaussian positional error in Å at outer iteration zero.
        end_sigma: Per-axis Gaussian positional error in Å at the final iteration.
        schedule: Annealing curve name, either ``"linear"`` or ``"cosine"``.
        iteration: Zero-based outer iteration index within the independent run.
        n_iterations: Total number of outer iterations in the independent run.

    Returns:
        Effective global Gaussian positional error in Å for the requested
        iteration.

    Raises:
        ValueError: If the schedule is unknown, the error bounds are invalid,
            or the iteration/count pair is invalid.
    """
    _validate_sigma_value("start_sigma", start_sigma)
    _validate_sigma_value("end_sigma", end_sigma)
    if end_sigma > start_sigma:
        raise ValueError("end_sigma must not exceed start_sigma")
    normalised_schedule = _validate_schedule(schedule)
    progress = dw_annealing_progress(iteration, n_iterations)
    if progress == 0.0:
        return float(start_sigma)
    if progress == 1.0:
        return float(end_sigma)
    if normalised_schedule == "linear":
        return float(start_sigma + (end_sigma - start_sigma) * progress)
    cosine_weight = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end_sigma + (start_sigma - end_sigma) * cosine_weight)
