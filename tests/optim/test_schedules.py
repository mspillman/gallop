"""Closed-form checks for learning-rate schedules, loss composition and default settings."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gallop.optim import local


class _FakeOptimizer:
    """Minimal optimizer-like object exposing mutable parameter groups."""

    def __init__(self) -> None:
        """Create two parameter groups, the second including beta values."""
        self.param_groups = [
            {"lr": 0.0, "betas": [0.9, 0.999]},
            {"lr": 0.0, "betas": [0.9, 0.999]},
        ]


def test_get_minimiser_settings_defaults_and_fresh_mutable_values() -> None:
    """Default minimiser settings match the documented contract and copy mutable lists."""
    structure = SimpleNamespace(hkl=np.zeros((17, 3)))
    settings = local.get_minimiser_settings(structure)
    expected_keys = {
        "n_reflections",
        "include_dw_factors",
        "chi2_solved",
        "n_iterations",
        "n_cooldown",
        "learning_rate",
        "learning_rate_schedule",
        "verbose",
        "use_progress_bar",
        "print_every",
        "check_min",
        "dtype",
        "device",
        "optimizer",
        "loss",
        "eps",
        "save_CIF",
        "streamlit",
        "torsion_shadowing",
        "Z_prime",
        "use_restraints",
        "include_PO",
        "PO_axis",
    }
    assert set(settings) == expected_keys
    assert settings["n_reflections"] == 17
    assert settings["n_iterations"] == 500
    assert settings["learning_rate"] == pytest.approx(5e-2)
    assert settings["learning_rate_schedule"] == "1cycle"
    assert settings["optimizer"] == "adam"
    assert settings["loss"] == "xlogx"
    assert settings["PO_axis"] == [0, 0, 1]
    settings["PO_axis"].append(9)
    assert local.get_minimiser_settings(structure)["PO_axis"] == [0, 0, 1]


def test_inverse_sqrt_schedule_matches_closed_form() -> None:
    """Inverse-square-root decay returns lr0 / sqrt(i + 1) and updates every param group."""
    optimizer = _FakeOptimizer()
    for iteration in (0, 1, 3, 8):
        expected = 0.3 / np.sqrt(iteration + 1.0)
        result = local.adjust_lr_1_over_sqrt(optimizer, iteration, 0.3)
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
        result = local.adjust_lr_1_cycle(
            optimizer, iteration, low, high, final, num_iterations
        )
        assert result == pytest.approx(lr)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(lr)
        assert optimizer.param_groups[1]["lr"] == pytest.approx(lr / 10.0)
        assert optimizer.param_groups[0]["betas"] == pytest.approx([b1, b2])
        assert optimizer.param_groups[0]["momentum"] == pytest.approx(b1)


def test_one_cycle_rejects_degenerate_final_window() -> None:
    """A final window shorter than two iterations has no warm-up slope and raises."""
    optimizer = _FakeOptimizer()
    with pytest.raises(ZeroDivisionError):
        local.adjust_lr_1_cycle(optimizer, 0, 0.01, 1.0, 1, 10)


def test_update_learning_rate_schedules_and_mutation() -> None:
    """Each named schedule returns its closed-form value and writes optimiser learning rates."""
    optimizer = _FakeOptimizer()
    schedule_array = [0.4, 0.2, 0.1]
    assert local.update_learning_rate(
        1, optimizer, 0.4, "sqrt", 5, 1, {}
    ) == pytest.approx(0.4 / np.sqrt(2))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.4 / np.sqrt(2))
    assert local.update_learning_rate(
        0, optimizer, 0.3, "constant", 5, 1, {}
    ) == pytest.approx(0.3)
    assert local.update_learning_rate(
        2, optimizer, schedule_array, "array", 5, 1, {}
    ) == pytest.approx(0.1)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.1)
    one_cycle = local.update_learning_rate(
        0, _FakeOptimizer(), 0.5, "1cycle", 10, 2, {}
    )
    assert one_cycle == pytest.approx(0.05)


def test_update_learning_rate_unknown_schedule_falls_back_to_one_cycle() -> None:
    """An unknown schedule name falls back to one-cycle on the first iteration."""
    optimizer = _FakeOptimizer()
    value = local.update_learning_rate(0, optimizer, 0.5, "mystery", 10, 2, {})
    assert value == pytest.approx(0.05)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_update_learning_rate_array_too_short_uses_last_or_raises() -> None:
    """An array schedule past the table uses the last value or raises depending on index."""
    optimizer = _FakeOptimizer()
    optimizer.param_groups[0]["lr"] = 0.123
    optimizer.param_groups[1]["lr"] = 0.456
    assert local.update_learning_rate(
        3, optimizer, [0.3, 0.2], "array", 5, 1, {}
    ) == pytest.approx(0.2)
    # Current fallback returns the last value without mutating optimizer lr.
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.123)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.456)
    with pytest.raises(ValueError, match="insufficient entries"):
        local.update_learning_rate(2, optimizer, [0.3, 0.2], "array", 5, 1, {})


def test_get_loss_string_and_callable_variants() -> None:
    """Loss composition matches analytic formulas for string names and callables."""
    chi_2 = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
    penalty = torch.tensor([0.5, 1.0, 1.5])
    min_chi = chi_2.detach().min()
    assert torch.allclose(
        local.get_loss(chi_2, penalty, "sum", "constant"), (chi_2 + penalty).sum()
    )
    assert torch.allclose(
        local.get_loss(chi_2, penalty, "sum", "min_chi2"),
        (chi_2 + min_chi * penalty).sum(),
    )
    assert torch.allclose(
        local.get_loss(chi_2, penalty, "sse", "constant"),
        ((chi_2 + penalty) ** 2).sum(),
    )
    assert torch.allclose(
        local.get_loss(chi_2, penalty, "xlogx", "constant"),
        ((torch.log(chi_2) * chi_2) + penalty).sum(),
    )
    assert torch.allclose(
        local.get_loss(chi_2, penalty, None, "constant"), (chi_2 + penalty).sum()
    )
    assert torch.allclose(
        local.get_loss(chi_2, penalty, lambda c, p: (c + p).mean(), "constant"),
        (chi_2 + penalty).mean(),
    )
    assert torch.allclose(
        local.get_loss(chi_2, penalty, lambda c: c.sum(), "constant"), chi_2.sum()
    )


def test_get_loss_restraint_weight_detaches_chi_scale() -> None:
    """Non-constant restraint weighting uses a detached chi-squared scale."""
    chi_2 = torch.tensor([1.0, 3.0], requires_grad=True)
    penalty = torch.tensor([2.0, 4.0], requires_grad=True)
    result = local.get_loss(chi_2, penalty, "sum", "min_chi2")
    result.backward()
    assert chi_2.grad is not None
    assert penalty.grad is not None
    assert torch.allclose(chi_2.grad, torch.ones(2))
    assert torch.allclose(penalty.grad, torch.tensor([1.0, 1.0]))
