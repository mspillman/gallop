"""Fused intensity dispatch tests for resolved kernel option forwarding."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from gallop.core import geometry, intensities
from gallop.core.backends import selector as backend_selector
from tests.core.backend_fixtures import (
    _always_cuda,
    _cpu_problem,
    _geometry_inputs,
    _intensity_inputs,
)


def _fake_fused_module(
    resolve_calls: list[dict[str, Any]],
    calculate_calls: list[dict[str, Any]],
    output: torch.Tensor,
) -> SimpleNamespace:
    """Build a fake fused intensity module recording option resolution and dispatch."""
    sentinel_options = object()

    def resolve_options(
        fast_trig: bool | None = None,
        blocks: tuple[int, int, int, int] | None = None,
    ) -> object:
        """Record explicit option resolution arguments and return a sentinel."""
        resolve_calls.append({"fast_trig": fast_trig, "blocks": blocks})
        return sentinel_options

    def calculate(
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Record fused dispatch arguments and return the configured output."""
        del args
        calculate_calls.append(dict(kwargs))
        return output

    return SimpleNamespace(
        resolve_intensity_kernel_options=resolve_options,
        calculate_intensities=calculate,
        Unsupported=RuntimeError,
        _sentinel_options=sentinel_options,
    )


def test_fused_dispatch_forwards_resolved_intensity_options(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolved blocks and fast-trig are resolved in the fused module and passed as kernel options."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    inputs = _intensity_inputs(intt)
    output = torch.full((1, 2), 3.0)
    resolve_calls: list[dict[str, Any]] = []
    calculate_calls: list[dict[str, Any]] = []
    module = _fake_fused_module(resolve_calls, calculate_calls, output)
    monkeypatch.setattr(backend_selector, "_is_cuda", _always_cuda)
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        module,
        raising=False,
    )
    result = intensities.calculate_intensities(
        inputs,
        coords,
        backend="fused",
        coords_sample_major=True,
        intensity_block_sizes=(32, 8, 64, 4),
        intensity_fast_trig=False,
    )
    assert result is output
    assert resolve_calls == [{"fast_trig": False, "blocks": (32, 8, 64, 4)}]
    assert calculate_calls[0]["kernel_options"] is module._sentinel_options
    assert calculate_calls[0]["coords_sample_major"] is True


def test_fused_dispatch_preserves_process_defaults_without_resolved_options(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitted resolved options keep the existing fused dispatch without option resolution."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    inputs = _intensity_inputs(intt)
    atom_major = coords.permute(1, 2, 0).contiguous()
    output = torch.full((1, 2), 4.0)
    resolve_calls: list[dict[str, Any]] = []
    calculate_calls: list[dict[str, Any]] = []
    module = _fake_fused_module(resolve_calls, calculate_calls, output)
    monkeypatch.setattr(backend_selector, "_is_cuda", _always_cuda)
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        module,
        raising=False,
    )
    result = intensities.calculate_intensities(
        inputs,
        atom_major,
        backend="fused",
        coords_sample_major=False,
    )
    assert result is output
    assert resolve_calls == []
    assert "kernel_options" not in calculate_calls[0]
    assert calculate_calls[0]["coords_sample_major"] is False
