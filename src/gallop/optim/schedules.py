"""Learning-rate schedules for the local optimiser."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_UPPER_BETA1 = 0.95
DEFAULT_LOWER_BETA1 = 0.85
DEFAULT_UPPER_BETA2 = 0.9
DEFAULT_LOWER_BETA2 = 0.9
MIN_ONE_CYCLE_COOLDOWN = 1
MIN_ONE_CYCLE_WARMUP_ITERATIONS = 2
DEFAULT_ONE_CYCLE_BOUNDS: dict[str, float] = {
    "upperb1": DEFAULT_UPPER_BETA1,
    "lowb1": DEFAULT_LOWER_BETA1,
    "upperb2": DEFAULT_UPPER_BETA2,
    "lowb2": DEFAULT_LOWER_BETA2,
}


def validate_one_cycle_window(
    schedule: str, n_iterations: int, n_cooldown: int
) -> None:
    """Validate the shared 1cycle cooldown window for one schedule configuration.

    Other schedules are unaffected. For the 1cycle schedule the cooldown length
    must be at least :data:`MIN_ONE_CYCLE_COOLDOWN` and at least
    :data:`MIN_ONE_CYCLE_WARMUP_ITERATIONS` iterations must remain outside
    cooldown.

    Raises:
        ValueError: If the 1cycle cooldown window is invalid.
    """
    if str(schedule).lower() != "1cycle":
        return
    if (
        n_cooldown < MIN_ONE_CYCLE_COOLDOWN
        or n_iterations - n_cooldown < MIN_ONE_CYCLE_WARMUP_ITERATIONS
    ):
        raise ValueError(
            "1cycle learning-rate schedule requires "
            f"n_cooldown >= {MIN_ONE_CYCLE_COOLDOWN} and at least "
            f"{MIN_ONE_CYCLE_WARMUP_ITERATIONS} iterations outside cooldown, got "
            f"n_iterations={n_iterations}, n_cooldown={n_cooldown}"
        )


def adjust_lr_1_over_sqrt(
    optimizer: Any, iteration: int, learning_rate: float
) -> float:
    """Decay the learning rate by one over the square root of iteration plus one."""
    lr = learning_rate * 1 / np.sqrt((iteration) + 1.0)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return cast(float, lr)


def adjust_lr_1_cycle(
    optimizer: Any,
    iteration: int,
    low: float,
    high: float,
    final: int,
    num_iterations: int,
    upperb1: float = DEFAULT_UPPER_BETA1,
    lowb1: float = DEFAULT_LOWER_BETA1,
    upperb2: float = DEFAULT_UPPER_BETA2,
    lowb2: float = DEFAULT_LOWER_BETA2,
) -> float:
    """Apply the one-cycle learning-rate, beta and momentum schedule for one iteration.

    Args:
        optimizer: PyTorch-compatible optimizer with mutable parameter groups.
        iteration: Current optimiser iteration index.
        low: Initial learning rate.
        high: Maximum learning rate.
        final: Number of iterations outside the cooldown phase.
        num_iterations: Total number of optimiser iterations.
        upperb1: Maximum beta1 / momentum value.
        lowb1: Minimum beta1 / momentum value.
        upperb2: Maximum beta2 value.
        lowb2: Minimum beta2 value.

    Returns:
        Current learning rate.

    Raises:
        ValueError: If ``final < 2`` or ``num_iterations <= final``, which
            would create a zero-length warm-up/cooldown slope.

    Note:
        :func:`update_learning_rate` and local-config resolution validate the
        same window before calling this helper; direct calls are validated
        here as well.
    """
    if final < 2 or num_iterations <= final:
        raise ValueError(
            "1cycle schedule requires final >= 2 and num_iterations > final "
            f"(at least one cooldown iteration), got final={final}, "
            f"num_iterations={num_iterations}"
        )
    n_warmup = final // 2
    n_down = final - n_warmup
    increment_up = (high - low) / n_warmup
    increment_down = (high - low) / n_down
    b1_increment_up = (upperb1 - lowb1) / n_warmup
    b1_increment_down = (upperb1 - lowb1) / n_down
    b2_increment_up = (upperb2 - lowb2) / n_warmup
    b2_increment_down = (upperb2 - lowb2) / n_down
    final_increment = low / (num_iterations - final)
    lr, b1, b2 = 0.0, 0.0, 0.0
    if iteration < n_warmup:
        lr = increment_up * iteration + low
        b1 = upperb1 - b1_increment_up * iteration
        b2 = lowb2 + b2_increment_up * iteration
    elif iteration <= final:
        steps_down = iteration - n_warmup
        lr = high - increment_down * steps_down
        b1 = lowb1 + b1_increment_down * steps_down
        b2 = upperb2 - b2_increment_down * steps_down
    else:
        lr = low - (final_increment * (iteration - final))
        b1 = upperb1
        b2 = lowb2
    for i, param_group in enumerate(optimizer.param_groups):
        if i == 0:
            param_group["lr"] = lr
        else:
            # Slower updates for the second parameter group, i.e. PO factor.
            param_group["lr"] = lr / 10
        if "betas" in param_group.keys():
            if len(param_group["betas"]) <= 2:
                param_group["betas"] = [b1, b2]
            else:
                param_group["betas"][0] = b1
                param_group["betas"][1] = b2
        param_group["momentum"] = b1
    return lr


def update_learning_rate(
    i: int,
    optimizer: Any,
    learning_rate: float | np.ndarray | Sequence[float],
    learning_rate_schedule: str,
    n_iterations: int,
    n_cooldown: int,
    b_bounds_1_cycle: dict[str, float],
) -> float:
    """Apply the selected learning-rate schedule at iteration i and return the current rate.

    Args:
        i: Zero-based optimisation iteration index.
        optimizer: PyTorch-compatible optimizer with mutable parameter groups.
        learning_rate: Scalar rate or per-iteration array/sequence of rates for
            the ``array`` schedule.
        learning_rate_schedule: One of ``1cycle``, ``sqrt``, ``constant`` or
            ``array`` (case-insensitive).
        n_iterations: Total number of optimiser iterations.
        n_cooldown: Number of one-cycle cooldown iterations at the end,
            after ``n_iterations - n_cooldown`` iterations outside cooldown.
        b_bounds_1_cycle: Beta bounds forwarded to the one-cycle schedule.

    Returns:
        Current learning rate.

    Raises:
        ValueError: If the schedule is unknown, the ``array`` schedule is given
            a non-sequence rate or an empty array, or the ``1cycle`` cooldown
            window is invalid.
    """
    schedule = learning_rate_schedule.lower()
    if schedule not in {"1cycle", "sqrt", "constant", "array"}:
        raise ValueError(
            f"unknown learning-rate schedule {learning_rate_schedule!r}; "
            "choose one of: 1cycle, sqrt, constant, array"
        )
    lr = 0.0
    if schedule in {"1cycle", "sqrt", "constant"}:
        scalar_rate = cast(float, learning_rate)
        if schedule == "1cycle":
            validate_one_cycle_window(schedule, n_iterations, n_cooldown)
            lr = adjust_lr_1_cycle(
                optimizer,
                i,
                scalar_rate / 10,
                scalar_rate,
                n_iterations - n_cooldown,
                n_iterations,
                **b_bounds_1_cycle,
            )
        elif schedule == "sqrt":
            lr = adjust_lr_1_over_sqrt(optimizer, i, scalar_rate)
        else:
            lr = scalar_rate
    else:
        if isinstance(learning_rate, np.ndarray):
            if learning_rate.ndim != 1:
                raise ValueError(
                    "learning-rate schedule 'array' requires a sequence of rates "
                    f"as a 1-D numpy array, got {learning_rate.ndim}-D array with "
                    f"shape {learning_rate.shape}"
                )
            array_rate: np.ndarray | Sequence[float] = learning_rate
        elif isinstance(learning_rate, (str, bytes, bytearray)) or not isinstance(
            learning_rate, Sequence
        ):
            raise ValueError(
                "learning-rate schedule 'array' requires a sequence of rates "
                f"(list, tuple or 1-D numpy array), got {type(learning_rate).__name__}"
            )
        else:
            array_rate = learning_rate
        if len(array_rate) == 0:
            raise ValueError("Learning-rate array must not be empty")
        if i >= len(array_rate):
            logger.warning("Insufficient entries in list, using last value")
            lr = float(array_rate[-1])
        else:
            lr = float(array_rate[i])
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
    return float(lr)
