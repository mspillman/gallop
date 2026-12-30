"""Closed-form checks for learning-rate schedules, loss composition and default settings."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gallop.optim import local, schedules


class _FakeOptimizer:
    """Minimal optimizer-like object exposing mutable parameter groups."""

    def __init__(self) -> None:
        """Create two parameter groups, the second including beta values."""
        self.param_groups = [
            {"lr": 0.0, "betas": [0.9, 0.999]},
            {"lr": 0.0, "betas": [0.9, 0.999]},
        ]


def test_inverse_sqrt_schedule_matches_closed_form() -> None:
    """Inverse-square-root decay returns lr0 / sqrt(i + 1) and updates every param group."""
    optimizer = _FakeOptimizer()
    for iteration in (0, 1, 3, 8):
        expected = 0.3 / np.sqrt(iteration + 1.0)
        result = schedules.adjust_lr_1_over_sqrt(optimizer, iteration, 0.3)
        assert result == pytest.approx(expected)
        for group in optimizer.param_groups:
            assert group["lr"] == pytest.approx(expected)


def test_one_cycle_schedule_matches_piecewise_formula_and_updates_groups() -> None:
    """One-cycle schedule follows warm-up, cool-down and tail pieces and updates betas/momentum."""
    optimizer = _FakeOptimizer()
    low, high, final, num_iterations = 0.01, 1.0, 4, 10
    increment = (high - low) / (final // 2)
    b1_inc = (0.95 - 0.85) / (final // 2)
    b2_inc = (0.9 - 0.9) / (final // 2)
    final_inc = low / (num_iterations - final)
    expected = {
        0: (low, 0.95, 0.9),
        1: (low + increment, 0.95 - b1_inc, 0.9 + b2_inc),
        2: (high, 0.85, 0.9),
        3: (high - increment, 0.85 + b1_inc, 0.9 - b2_inc),
        4: (low, 0.95, 0.9),
        5: (low - final_inc, 0.95, 0.9),
    }
    for iteration, (lr, b1, b2) in expected.items():
        result = schedules.adjust_lr_1_cycle(
            optimizer, iteration, low, high, final, num_iterations
        )
        assert result == pytest.approx(lr)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(lr)
        assert optimizer.param_groups[1]["lr"] == pytest.approx(lr / 10.0)
        assert optimizer.param_groups[0]["betas"] == pytest.approx([b1, b2])
        assert optimizer.param_groups[1]["betas"] == pytest.approx([b1, b2])
        assert optimizer.param_groups[0]["momentum"] == pytest.approx(b1)


def test_one_cycle_updates_first_two_betas_in_long_beta_groups() -> None:
    """Parameter groups with more than two betas update entries 0 and 1 without clobbering entry 2."""
    optimizer = _FakeOptimizer()
    for group in optimizer.param_groups:
        group["betas"] = [0.9, 0.999, 0.5]
    schedules.adjust_lr_1_cycle(optimizer, 0, 0.01, 1.0, 4, 10)
    for group in optimizer.param_groups:
        assert group["betas"] == pytest.approx([0.95, 0.9, 0.5])


def test_one_cycle_odd_warmup_window_stays_within_bounds() -> None:
    """Odd warm-up windows keep learning rates non-negative and beta values bounded."""
    optimizer = _FakeOptimizer()
    for iteration in range(4):
        lr = schedules.adjust_lr_1_cycle(optimizer, iteration, 0.05, 0.5, 3, 4)
        assert lr >= 0.0
        for group in optimizer.param_groups:
            assert group["lr"] >= 0.0
            assert 0.85 <= group["betas"][0] <= 0.95
            assert 0.9 <= group["betas"][1] <= 0.9


def test_one_cycle_supports_single_cooldown_iteration() -> None:
    """A single cooldown iteration has a valid non-zero tail slope and schedule window."""
    optimizer = _FakeOptimizer()
    learning_rate = 0.5
    expected = [0.05, 0.275, 0.5, 0.275, 0.05]
    for iteration, lr in enumerate(expected):
        assert schedules.update_learning_rate(
            iteration, optimizer, learning_rate, "1cycle", 5, 1, {}
        ) == pytest.approx(lr)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(lr)


def test_one_cycle_rejects_degenerate_final_window() -> None:
    """Direct schedule calls reject degenerate windows with a clear ValueError."""
    optimizer = _FakeOptimizer()
    for final, num_iterations in ((1, 10), (0, 10), (4, 4), (4, 3)):
        with pytest.raises(ValueError, match="final >= 2"):
            schedules.adjust_lr_1_cycle(optimizer, 0, 0.01, 1.0, final, num_iterations)


@pytest.mark.parametrize(
    ("n_iterations", "n_cooldown"),
    [(2, 1), (5, 0), (5, 4), (3, 0)],
)
def test_update_learning_rate_rejects_degenerate_one_cycle_window(
    n_iterations: int, n_cooldown: int
) -> None:
    """The 1cycle schedule rejects windows without one cooldown and two outside-cooldown steps."""
    optimizer = _FakeOptimizer()
    with pytest.raises(ValueError, match="n_cooldown"):
        schedules.update_learning_rate(
            0, optimizer, 0.5, "1cycle", n_iterations, n_cooldown, {}
        )
    assert optimizer.param_groups[0]["lr"] == 0.0


def test_update_learning_rate_schedules_and_mutation() -> None:
    """Each named schedule returns its closed-form value and writes optimiser learning rates."""
    optimizer = _FakeOptimizer()
    schedule_array = [0.4, 0.2, 0.1]
    assert schedules.update_learning_rate(
        1, optimizer, 0.4, "sqrt", 5, 1, {}
    ) == pytest.approx(0.4 / np.sqrt(2))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.4 / np.sqrt(2))
    assert schedules.update_learning_rate(
        0, optimizer, 0.3, "constant", 5, 1, {}
    ) == pytest.approx(0.3)
    assert schedules.update_learning_rate(
        2, optimizer, schedule_array, "array", 5, 1, {}
    ) == pytest.approx(0.1)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.1)
    one_cycle = schedules.update_learning_rate(
        0, _FakeOptimizer(), 0.5, "1cycle", 10, 2, {}
    )
    assert one_cycle == pytest.approx(0.05)


def test_update_learning_rate_unknown_schedule_raises_at_entry() -> None:
    """Unknown schedule names are rejected consistently on every iteration."""
    for iteration in (0, 3):
        optimizer = _FakeOptimizer()
        with pytest.raises(ValueError, match="unknown learning-rate schedule"):
            schedules.update_learning_rate(
                iteration, optimizer, 0.5, "mystery", 10, 2, {}
            )


def test_update_learning_rate_array_out_of_range_uses_last_and_updates_lr() -> None:
    """An array schedule past its final entry uses the last value and updates every param group."""
    optimizer = _FakeOptimizer()
    optimizer.param_groups[0]["lr"] = 0.123
    optimizer.param_groups[1]["lr"] = 0.456
    for iteration in (2, 3):
        optimizer.param_groups[0]["lr"] = 0.123
        optimizer.param_groups[1]["lr"] = 0.456
        assert schedules.update_learning_rate(
            iteration, optimizer, [0.3, 0.2], "array", 5, 1, {}
        ) == pytest.approx(0.2)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.2)
        assert optimizer.param_groups[1]["lr"] == pytest.approx(0.2)


def test_update_learning_rate_array_schedule_rejects_multidimensional_array() -> None:
    """A multidimensional ndarray is rejected with a clear 1-D shape error."""
    optimizer = _FakeOptimizer()
    with pytest.raises(ValueError, match="1-D numpy array"):
        schedules.update_learning_rate(
            0, optimizer, np.zeros((2, 2)), "array", 5, 1, {}
        )


def test_update_learning_rate_empty_array_raises() -> None:
    """An empty learning-rate array fails with a clear ValueError."""
    optimizer = _FakeOptimizer()
    with pytest.raises(ValueError, match="must not be empty"):
        schedules.update_learning_rate(0, optimizer, [], "array", 5, 1, {})


def test_update_learning_rate_array_schedule_requires_sequence() -> None:
    """Scalar or otherwise non-sequence rates fail clearly for the array schedule."""
    optimizer = _FakeOptimizer()
    for invalid in (0.05, 3, "0.1", np.array(0.1)):
        with pytest.raises(ValueError, match="requires a sequence of rates"):
            schedules.update_learning_rate(
                0,
                optimizer,
                invalid,
                "array",
                5,
                1,
                {},  # type: ignore[arg-type]
            )
    assert schedules.update_learning_rate(
        0, optimizer, (0.3, 0.2), "array", 5, 1, {}
    ) == pytest.approx(0.3)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.3)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.3)


def test_get_loss_string_and_callable_variants() -> None:
    """Loss composition matches analytic formulas for string names and callables."""
    chisqd = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
    penalty = torch.tensor([0.5, 1.0, 1.5])
    min_chi = chisqd.detach().min()
    assert torch.allclose(
        local.get_loss(chisqd, penalty, "sum", "constant"), (chisqd + penalty).sum()
    )
    assert torch.allclose(
        local.get_loss(chisqd, penalty, "sum", "min_chisqd"),
        (chisqd + min_chi * penalty).sum(),
    )
    assert torch.allclose(
        local.get_loss(chisqd, penalty, "sse", "constant"),
        (chisqd**2).sum() + penalty.sum(),
    )
    assert torch.allclose(
        local.get_loss(chisqd, penalty, "xlogx", "constant"),
        ((torch.log(chisqd) * chisqd) + penalty).sum(),
    )
    total = chisqd + penalty
    assert torch.allclose(
        local.get_loss(chisqd, penalty, "log_sum", "constant"),
        torch.log(total.sum()),
    )
    assert torch.allclose(
        local.get_loss(chisqd, penalty, "log_mean", "constant"),
        torch.log(total.mean()),
    )
    for loss_name in ("log_sum", "log_mean"):
        grad_input = chisqd.detach().clone().requires_grad_(True)
        result = local.get_loss(grad_input, penalty, loss_name, "constant")
        result.backward()
        assert torch.isfinite(result)
        assert grad_input.grad is not None
        assert torch.isfinite(grad_input.grad).all()
    assert torch.allclose(
        local.get_loss(chisqd, penalty, None, "constant"), (chisqd + penalty).sum()
    )
    assert torch.allclose(
        local.get_loss(chisqd, penalty, lambda c, p: (c + p).mean(), "constant"),
        (chisqd + penalty).mean(),
    )
    assert torch.allclose(
        local.get_loss(chisqd, penalty, lambda c: c.sum(), "constant"), chisqd.sum()
    )


def test_get_loss_restraint_weight_detaches_chi_scale() -> None:
    """Non-constant restraint weighting uses a detached chi-squared scale."""
    chisqd = torch.tensor([1.0, 3.0], requires_grad=True)
    penalty = torch.tensor([2.0, 4.0], requires_grad=True)
    result = local.get_loss(chisqd, penalty, "sum", "min_chisqd")
    result.backward()
    assert chisqd.grad is not None
    assert penalty.grad is not None
    assert torch.allclose(chisqd.grad, torch.ones(2))
    assert torch.allclose(penalty.grad, torch.tensor([1.0, 1.0]))


@pytest.mark.parametrize(
    "weight_type", ["MIN_CHISQD", "Constant", "min", "chisqd_extra", "chi"]
)
def test_get_loss_rejects_noncanonical_restraint_weight_names(weight_type: str) -> None:
    """Restraint weight types match exact canonical names, not substrings or case variants."""
    chisqd = torch.tensor([1.0, 2.0])
    penalty = torch.tensor([0.5, 0.5])
    with pytest.raises(ValueError, match="unknown restraint weight type"):
        local.get_loss(chisqd, penalty, "sum", weight_type)


@pytest.mark.parametrize("weight_type", ["constant", "chisqd", "min_chisqd"])
def test_get_loss_callable_receives_weighted_penalty(weight_type: str) -> None:
    """A two-argument callable loss receives the weighted restraint penalty."""
    values = torch.tensor([2.0, 5.0, 9.0])
    penalty = torch.tensor([0.3, 0.7, 1.1])
    if weight_type == "constant":
        scale = torch.ones_like(values)
    elif weight_type == "chisqd":
        scale = values.clone()
    else:
        scale = torch.full_like(values, float(values.min()))
    expected_weighted = scale * penalty

    def weighted_mean(
        chisqd_values: torch.Tensor, weighted: torch.Tensor
    ) -> torch.Tensor:
        """Combine chi-squared and the weighted restraint penalty into a mean loss."""
        return (chisqd_values + weighted).mean()

    chisqd_leaf = values.clone().requires_grad_(True)
    penalty_leaf = penalty.clone().requires_grad_(True)
    result = local.get_loss(chisqd_leaf, penalty_leaf, weighted_mean, weight_type)
    assert torch.allclose(result, (values + expected_weighted).mean(), atol=1e-7)
    result.backward()
    assert penalty_leaf.grad is not None
    assert torch.allclose(penalty_leaf.grad, scale / values.numel(), atol=1e-7)
    assert chisqd_leaf.grad is not None
    assert torch.allclose(
        chisqd_leaf.grad,
        torch.full_like(values, 1.0 / values.numel()),
        atol=1e-7,
    )
    one_argument = local.get_loss(
        values.clone(), penalty.clone(), lambda c: c.sum(), weight_type
    )
    assert torch.allclose(one_argument, values.sum())


def test_get_loss_callable_internal_type_error_propagates_without_retry() -> None:
    """A TypeError raised inside a two-argument loss callable is not retried as one argument."""
    chisqd = torch.tensor([1.0, 2.0])
    penalty = torch.tensor([0.5, 0.5])
    calls: list[int] = []

    def raising_loss(
        chisqd_values: torch.Tensor, weighted: torch.Tensor
    ) -> torch.Tensor:
        """Raise a TypeError from inside the callable body after recording the call."""
        del chisqd_values, weighted
        calls.append(1)
        raise TypeError("inner loss failure")

    with pytest.raises(TypeError, match="inner loss failure"):
        local.get_loss(chisqd, penalty, raising_loss, "constant")
    assert len(calls) == 1


def test_get_loss_callable_arity_dispatches_once() -> None:
    """One-argument, two-argument and variadic callables are each invoked exactly once."""
    chisqd = torch.tensor([1.0, 2.0])
    penalty = torch.tensor([0.5, 1.5])
    one_calls: list[int] = []

    def one_argument(chisqd_values: torch.Tensor) -> torch.Tensor:
        """Return the chi-squared sum after recording the call."""
        one_calls.append(1)
        return chisqd_values.sum()

    def variadic(*values: torch.Tensor) -> torch.Tensor:
        """Combine the first two positional tensor arguments by summing them."""
        return (values[0] + values[1]).sum()

    assert torch.allclose(
        local.get_loss(chisqd, penalty, one_argument, "constant"), chisqd.sum()
    )
    assert len(one_calls) == 1
    assert torch.allclose(
        local.get_loss(chisqd, penalty, variadic, "constant"), (chisqd + penalty).sum()
    )
