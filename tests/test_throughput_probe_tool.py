"""Tests for the standalone throughput probe tool's device reporting."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch


def _load_throughput_probe_tool() -> ModuleType:
    """Load tests/tools/throughput_probe.py as an importable test module."""
    tool_path = Path(__file__).resolve().parent / "tools" / "throughput_probe.py"
    tools_dir = str(tool_path.parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    spec = importlib.util.spec_from_file_location(
        "throughput_probe_tool_under_test", tool_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_device_summary_reports_requested_cuda_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-zero --device cuda:N reports the queried GPU rather than GPU 0."""
    module = _load_throughput_probe_tool()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda index: (8, 6) if int(index) == 1 else (7, 5),
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda index: f"Test GPU {int(index)}"
    )
    summary = module._device_summary("cuda:1")
    assert summary == {
        "device": "cuda:1",
        "name": "Test GPU 1",
        "compute_capability": "sm_86",
    }
    default_summary = module._device_summary("auto")
    assert default_summary["device"] == "cuda:0"
    assert default_summary["name"] == "Test GPU 0"
