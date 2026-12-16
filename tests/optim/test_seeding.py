"""Reproducibility and backend-flag checks for seed_everything."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
import random

import numpy as np
import torch

from gallop.optim import seed_everything


@contextmanager
def _preserved_global_state() -> Iterator[None]:
    """Restore PYTHONHASHSEED and process RNG generators after the block."""
    old_hash_seed = os.environ.get("PYTHONHASHSEED")
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = None
    if torch.cuda.is_initialized():
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        if old_hash_seed is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = old_hash_seed
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def test_seed_everything_reproduces_python_numpy_and_torch_draws() -> None:
    """Repeated calls with the same seed reproduce draws from all three generators."""
    with _preserved_global_state():
        os.environ.pop("PYTHONHASHSEED", None)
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


def test_seed_everything_change_backend_sets_deterministic_cudnn_flags() -> None:
    """change_backend enables deterministic cuDNN and disables the benchmark heuristic."""
    original_deterministic = torch.backends.cudnn.deterministic
    original_benchmark = torch.backends.cudnn.benchmark
    try:
        with _preserved_global_state():
            seed_everything(99, change_backend=True)
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False
    finally:
        torch.backends.cudnn.deterministic = original_deterministic
        torch.backends.cudnn.benchmark = original_benchmark
