"""Tests for the single device-resolution policy."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gallop.core import device as device_module
from gallop.core.device import resolve_device


def test_resolve_device_cpu_and_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit CPU is preserved and auto falls back to CPU when CUDA is unavailable."""
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device(None) == torch.device("cpu")
    assert resolve_device("auto") == torch.device("cpu")


def test_resolve_device_cuda_requires_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit CUDA requests fail clearly when CUDA is unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda:0")


def test_resolve_device_checks_cuda_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA index outside the reported device count is rejected."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(ValueError, match="out of range"):
        resolve_device("cuda:1")


def test_resolve_device_rejects_multi_and_unknown_specs() -> None:
    """The multi-GPU dispatch placeholder and malformed specs are not concrete devices."""
    with pytest.raises(ValueError, match="concrete device"):
        resolve_device("multi")
    with pytest.raises(ValueError, match="invalid device"):
        resolve_device("not-a-device")
    with pytest.raises(ValueError, match="unsupported device type"):
        resolve_device(torch.device("meta"))


def test_resolve_device_is_the_only_production_constructor() -> None:
    """Production code constructs torch.device objects only in the device policy module."""
    package_root = Path(device_module.__file__).resolve().parents[1]
    offenders: list[str] = []
    for path in package_root.rglob("*.py"):
        if path.resolve() == Path(device_module.__file__).resolve():
            continue
        if "torch.device(" in path.read_text(encoding="utf-8"):
            offenders.append(str(path.relative_to(package_root)))
    assert offenders == []
