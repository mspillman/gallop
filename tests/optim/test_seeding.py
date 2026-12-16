"""Reproducibility and backend-flag checks for seed_everything."""
from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch

from gallop.optim import seed_everything


def test_seed_everything_reproduces_python_numpy_and_torch_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated calls with the same seed reproduce draws from all three generators."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    seed_everything(4321)
    first = (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )
    seed_everything(4321)
    second = (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )
    assert first == second
    assert os.environ["PYTHONHASHSEED"] == "4321"


def test_seed_everything_change_backend_sets_deterministic_cudnn_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """change_backend enables deterministic cuDNN and disables the benchmark heuristic."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    original_deterministic = torch.backends.cudnn.deterministic
    original_benchmark = torch.backends.cudnn.benchmark
    try:
        seed_everything(99, change_backend=True)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
    finally:
        torch.backends.cudnn.deterministic = original_deterministic
        torch.backends.cudnn.benchmark = original_benchmark
