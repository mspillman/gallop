"""
Deterministic random-seeding helper for reproducible optimisation runs.
"""

import random

import numpy as np
import torch


def seed_everything(seed: int = 1234, change_backend: bool = False) -> None:
    """
    Set random seeds for everything.
    Note that at the moment, CUDA (which is used by PyTorch) is not
    deterministic for some operations and as a result, GALLOP runs from
    the same seed may still produce different result.
    See here for more details:
        https://pytorch.org/docs/stable/notes/randomness.html

    Args:
        seed (int, optional): Set the random seed to be used.
            Defaults to 1234.
        change_backend (bool, optional): When True, request deterministic
            cuDNN/CUBLAS settings via ``torch.use_deterministic_algorithms``
            and ``torch.backends.cudnn.deterministic``. Defaults to False
            because CUDA kernels remain non-deterministic for some operations
            and deterministic mode can reject unsupported kernels.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if change_backend:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
