"""Tests for the global Gaussian positional-error Debye-Waller annealing helpers."""

from __future__ import annotations

import math

import pytest

from gallop.optim.dw_annealing import (
    DW_ANNEALING_MAX_BOOST,
    DW_ANNEALING_MAX_SIGMA,
    DW_ANNEALING_SCHEDULES,
    dw_annealing_progress,
    dw_annealing_sigma,
    dw_boost_from_sigma,
    sigma_from_dw_boost,
)

DW_FACTOR = 8.0 * math.pi**2


def test_dw_sigma_boost_conversions_match_paper_relation() -> None:
    """Additive boost and Gaussian positional error convert through 8*pi^2*sigma^2."""
    assert dw_boost_from_sigma(0.0) == 0.0
    assert dw_boost_from_sigma(0.5) == pytest.approx(DW_FACTOR * 0.25)
    assert dw_boost_from_sigma(0.5) == pytest.approx(19.7392, rel=1e-4)
    assert sigma_from_dw_boost(20.0) == pytest.approx(math.sqrt(20.0 / DW_FACTOR))
    assert sigma_from_dw_boost(dw_boost_from_sigma(0.37)) == pytest.approx(0.37)
    assert DW_ANNEALING_MAX_SIGMA == pytest.approx(
        math.sqrt(DW_ANNEALING_MAX_BOOST / DW_FACTOR)
    )
    for invalid in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            dw_boost_from_sigma(invalid)
        with pytest.raises(ValueError):
            sigma_from_dw_boost(invalid)


def test_dw_annealing_progress_endpoints_and_single_iteration() -> None:
    """Progress spans [0, 1] and a single iteration starts at progress zero."""
    assert dw_annealing_progress(0, 1) == 0.0
    assert dw_annealing_progress(0, 3) == 0.0
    assert dw_annealing_progress(2, 3) == pytest.approx(1.0)
    assert dw_annealing_progress(1, 3) == pytest.approx(0.5)
    assert dw_annealing_progress(2, 5) == pytest.approx(0.5)


def test_dw_annealing_linear_schedule_endpoints_and_midpoint() -> None:
    """Linear annealing descends from the start sigma to the end sigma."""
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.0,
        schedule="linear",
        iteration=0,
        n_iterations=3,
    ) == pytest.approx(0.5)
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.0,
        schedule="linear",
        iteration=1,
        n_iterations=3,
    ) == pytest.approx(0.25)
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.1,
        schedule="linear",
        iteration=2,
        n_iterations=3,
    ) == pytest.approx(0.1)
    assert dw_annealing_sigma(
        start_sigma=0.8,
        end_sigma=0.2,
        schedule="linear",
        iteration=0,
        n_iterations=1,
    ) == pytest.approx(0.8)
    assert (
        dw_annealing_sigma(
            start_sigma=0.6,
            end_sigma=0.1,
            schedule="linear",
            iteration=2,
            n_iterations=3,
        )
        == 0.1
    )
    assert (
        dw_annealing_sigma(
            start_sigma=0.6,
            end_sigma=0.1,
            schedule="cosine",
            iteration=2,
            n_iterations=3,
        )
        == 0.1
    )


def test_dw_annealing_cosine_schedule_endpoints_and_midpoint() -> None:
    """Cosine annealing follows the half-cosine curve between the sigma bounds."""
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.2,
        schedule="cosine",
        iteration=0,
        n_iterations=5,
    ) == pytest.approx(0.5)
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.2,
        schedule="cosine",
        iteration=2,
        n_iterations=5,
    ) == pytest.approx(0.35)
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.2,
        schedule="cosine",
        iteration=4,
        n_iterations=5,
    ) == pytest.approx(0.2)
    assert dw_annealing_sigma(
        start_sigma=0.5,
        end_sigma=0.2,
        schedule=" Cosine ",
        iteration=1,
        n_iterations=5,
    ) == pytest.approx(0.2 + 0.3 * 0.5 * (1.0 + math.cos(math.pi * 0.25)))


def test_dw_annealing_schedule_contract_constants() -> None:
    """The public schedule tuple and derived sigma cap match the settings contract."""
    assert DW_ANNEALING_SCHEDULES == ("linear", "cosine")
    assert DW_ANNEALING_MAX_BOOST == pytest.approx(500.0)
    assert dw_boost_from_sigma(DW_ANNEALING_MAX_SIGMA) == pytest.approx(
        DW_ANNEALING_MAX_BOOST
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "start_sigma": 0.5,
                "end_sigma": 0.0,
                "schedule": "exponential",
                "iteration": 0,
                "n_iterations": 2,
            },
            "schedule must be one of",
        ),
        (
            {
                "start_sigma": -0.1,
                "end_sigma": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "start_sigma",
        ),
        (
            {
                "start_sigma": 0.2,
                "end_sigma": 0.5,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "end_sigma must not exceed",
        ),
        (
            {
                "start_sigma": DW_ANNEALING_MAX_SIGMA + 0.01,
                "end_sigma": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "start_sigma",
        ),
        (
            {
                "start_sigma": float("nan"),
                "end_sigma": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "start_sigma",
        ),
        (
            {
                "start_sigma": 0.5,
                "end_sigma": 0.0,
                "schedule": "linear",
                "iteration": 2,
                "n_iterations": 2,
            },
            "iteration must be between",
        ),
        (
            {
                "start_sigma": 0.5,
                "end_sigma": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 0,
            },
            "n_iterations must be at least 1",
        ),
    ],
)
def test_dw_annealing_rejects_invalid_inputs(
    kwargs: dict[str, object], match: str
) -> None:
    """Invalid schedules, sigma bounds or iteration/count pairs raise clear value errors."""
    with pytest.raises(ValueError, match=match):
        dw_annealing_sigma(**kwargs)  # type: ignore[arg-type]
