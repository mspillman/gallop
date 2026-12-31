"""Tests for the global additive Debye-Waller annealing schedule helpers."""

from __future__ import annotations

import math

import pytest

from gallop.optim.dw_annealing import (
    DW_ANNEALING_MAX_BOOST,
    DW_ANNEALING_SCHEDULES,
    dw_annealing_boost,
    dw_annealing_progress,
)


def test_dw_annealing_progress_endpoints_and_single_iteration() -> None:
    """Progress spans [0, 1] and a single iteration starts at progress zero."""
    assert dw_annealing_progress(0, 1) == 0.0
    assert dw_annealing_progress(0, 3) == 0.0
    assert dw_annealing_progress(2, 3) == pytest.approx(1.0)
    assert dw_annealing_progress(1, 3) == pytest.approx(0.5)
    assert dw_annealing_progress(2, 5) == pytest.approx(0.5)


def test_dw_annealing_linear_schedule_endpoints_and_midpoint() -> None:
    """Linear annealing descends from the start boost to the end boost."""
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=0.0,
        schedule="linear",
        iteration=0,
        n_iterations=3,
    ) == pytest.approx(20.0)
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=0.0,
        schedule="linear",
        iteration=1,
        n_iterations=3,
    ) == pytest.approx(10.0)
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=2.0,
        schedule="linear",
        iteration=2,
        n_iterations=3,
    ) == pytest.approx(2.0)
    assert dw_annealing_boost(
        start_boost=30.0,
        end_boost=10.0,
        schedule="linear",
        iteration=0,
        n_iterations=1,
    ) == pytest.approx(30.0)
    assert (
        dw_annealing_boost(
            start_boost=20.1,
            end_boost=0.1,
            schedule="linear",
            iteration=2,
            n_iterations=3,
        )
        == 0.1
    )
    assert (
        dw_annealing_boost(
            start_boost=20.1,
            end_boost=0.1,
            schedule="cosine",
            iteration=2,
            n_iterations=3,
        )
        == 0.1
    )


def test_dw_annealing_cosine_schedule_endpoints_and_midpoint() -> None:
    """Cosine annealing follows the half-cosine curve between the boost bounds."""
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=4.0,
        schedule="cosine",
        iteration=0,
        n_iterations=5,
    ) == pytest.approx(20.0)
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=4.0,
        schedule="cosine",
        iteration=2,
        n_iterations=5,
    ) == pytest.approx(12.0)
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=4.0,
        schedule="cosine",
        iteration=4,
        n_iterations=5,
    ) == pytest.approx(4.0)
    assert dw_annealing_boost(
        start_boost=20.0,
        end_boost=4.0,
        schedule=" Cosine ",
        iteration=1,
        n_iterations=5,
    ) == pytest.approx(4.0 + 16.0 * 0.5 * (1.0 + math.cos(math.pi * 0.25)))


def test_dw_annealing_schedule_contract_constants() -> None:
    """The public schedule tuple and boost upper bound match the settings contract."""
    assert DW_ANNEALING_SCHEDULES == ("linear", "cosine")
    assert DW_ANNEALING_MAX_BOOST == pytest.approx(500.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "start_boost": 20.0,
                "end_boost": 0.0,
                "schedule": "exponential",
                "iteration": 0,
                "n_iterations": 2,
            },
            "schedule must be one of",
        ),
        (
            {
                "start_boost": -1.0,
                "end_boost": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "start_boost",
        ),
        (
            {
                "start_boost": 10.0,
                "end_boost": 20.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "end_boost must not exceed",
        ),
        (
            {
                "start_boost": 501.0,
                "end_boost": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "start_boost",
        ),
        (
            {
                "start_boost": float("nan"),
                "end_boost": 0.0,
                "schedule": "linear",
                "iteration": 0,
                "n_iterations": 2,
            },
            "start_boost",
        ),
        (
            {
                "start_boost": 20.0,
                "end_boost": 0.0,
                "schedule": "linear",
                "iteration": 2,
                "n_iterations": 2,
            },
            "iteration must be between",
        ),
        (
            {
                "start_boost": 20.0,
                "end_boost": 0.0,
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
    """Invalid schedules, bounds or iteration/count pairs raise clear value errors."""
    with pytest.raises(ValueError, match=match):
        dw_annealing_boost(**kwargs)  # type: ignore[arg-type]
