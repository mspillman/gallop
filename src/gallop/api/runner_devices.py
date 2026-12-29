"""Runtime Triton and CUDA capability probes for Runner metadata."""

from __future__ import annotations

import importlib.metadata

import torch


def _triton_version() -> str:
    """Return the installed Triton package version, or 'absent'."""
    try:
        return importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _cuda_arch(device: torch.device) -> str:
    """Return the CUDA compute-capability label for a device, or 'cpu'."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return "cpu"
    index = 0 if device.index is None else int(device.index)
    major, minor = torch.cuda.get_device_capability(index)
    return f"sm_{major}{minor}"
