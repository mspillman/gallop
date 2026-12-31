"""Runtime block-size resolution and plumbing tests for the Triton kernels."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from gallop.core import backends, geometry, intensities
from tests.core.backend_fixtures import (
    _clone_zm,
    _geometry_inputs,
    _gpu_problem,
    _intensity_inputs,
    _nonuniform_weights,
    _rel_max,
)

ti = pytest.importorskip("gallop.core.backends.intensities_triton")


def _fresh_intensity_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the module-level intensity kernel defaults through monkeypatch."""
    monkeypatch.setattr(ti, "_FAST_TRIG", True)
    monkeypatch.setattr(ti, "_BLOCKS_OVERRIDE", None)


def test_resolve_intensity_kernel_options_preserves_shipped_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted options resolve to the shipped fast-trig and accurate-trig block tuples."""
    _fresh_intensity_defaults(monkeypatch)
    fast = ti.resolve_intensity_kernel_options()
    assert fast.fast_trig is True
    assert fast.blocks == (128, 16, 128, 8)
    assert fast.blocks == (ti.BLOCK_S_FB, ti.BLOCK_R_FB, ti.BLOCK_S_FBB, ti.BLOCK_A_FB)
    assert ti._select_blocks(True) == fast.blocks

    accurate = ti.resolve_intensity_kernel_options(fast_trig=False)
    assert accurate.fast_trig is False
    assert accurate.blocks == (32, 16, 128, 4)
    assert accurate.blocks == (
        ti.BLOCK_S_FB_ACC,
        ti.BLOCK_R_FB_ACC,
        ti.BLOCK_S_FBB_ACC,
        ti.BLOCK_A_FB_ACC,
    )
    assert ti._select_blocks(False) == accurate.blocks


def test_configure_kernel_options_preserves_process_override_behaviour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """configure_kernel_options updates process defaults and wins over path defaults."""
    _fresh_intensity_defaults(monkeypatch)
    try:
        ti.configure_kernel_options(fast_trig=False, blocks=(64, 8, 32, 4))
        resolved = ti.resolve_intensity_kernel_options()
        assert resolved.fast_trig is False
        assert resolved.blocks == (64, 8, 32, 4)
        assert ti._select_blocks(True) == (64, 8, 32, 4)

        explicit = ti.resolve_intensity_kernel_options(
            fast_trig=True, blocks=(32, 16, 64, 8)
        )
        assert explicit.fast_trig is True
        assert explicit.blocks == (32, 16, 64, 8)

        ti.configure_kernel_options(fast_trig=True)
        assert ti._BLOCKS_OVERRIDE is None
        assert ti.resolve_intensity_kernel_options().blocks == (128, 16, 128, 8)
    finally:
        ti.configure_kernel_options()


def test_resolve_does_not_mutate_process_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit resolution for a tuning probe leaves global defaults untouched."""
    _fresh_intensity_defaults(monkeypatch)
    accurate = ti.resolve_intensity_kernel_options(fast_trig=False)
    assert accurate.blocks == (32, 16, 128, 4)
    assert ti._FAST_TRIG is True
    assert ti._BLOCKS_OVERRIDE is None
    assert ti.resolve_intensity_kernel_options().blocks == (128, 16, 128, 8)


def test_resolve_follows_module_block_constants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sweep scripts still tune by mutating the module block constants."""
    _fresh_intensity_defaults(monkeypatch)
    monkeypatch.setattr(ti, "BLOCK_S_FB", 64)
    monkeypatch.setattr(ti, "BLOCK_R_FB", 32)
    monkeypatch.setattr(ti, "BLOCK_S_FBB", 64)
    monkeypatch.setattr(ti, "BLOCK_A_FB", 4)
    monkeypatch.setattr(ti, "BLOCK_S_FB_ACC", 16)
    assert ti.resolve_intensity_kernel_options().blocks == (64, 32, 64, 4)
    assert ti.resolve_intensity_kernel_options(fast_trig=False).blocks == (
        16,
        16,
        128,
        4,
    )


@pytest.mark.parametrize(
    ("blocks", "exc_type", "match"),
    [
        ((1, 2, 3), ValueError, "four positive integers"),
        ((0, 16, 128, 8), ValueError, "must be positive"),
        ((128, -1, 128, 8), ValueError, "must be positive"),
        ((128, 24, 128, 8), ValueError, "power of two"),
        ((128, 16, 128, True), TypeError, "must be an integer"),
        ((128, 16, 128, 2.0), TypeError, "must be an integer"),
    ],
)
def test_invalid_intensity_block_sizes_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    blocks: tuple[Any, ...],
    exc_type: type[Exception],
    match: str,
) -> None:
    """Resolution, construction and process configuration reject malformed block tuples."""
    _fresh_intensity_defaults(monkeypatch)
    with pytest.raises(exc_type, match=match):
        ti.resolve_intensity_kernel_options(blocks=blocks)
    with pytest.raises(exc_type, match=match):
        ti.IntensityKernelOptions(fast_trig=True, blocks=blocks)
    with pytest.raises(exc_type, match=match):
        ti.configure_kernel_options(blocks=blocks)


class _KernelRecorder:
    """Wrap a Triton kernel and record each launch keyword dictionary."""

    def __init__(self, kernel: Any, calls: list[dict[str, Any]]) -> None:
        """Store the underlying kernel object and the shared call log."""
        self._kernel = kernel
        self._calls = calls

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., Any]:
        """Return a launcher that records keyword arguments before delegating."""

        def launch(*args: Any, **kwargs: Any) -> Any:
            """Record one launch and execute the wrapped kernel."""
            self._calls.append(dict(kwargs))
            return self._kernel[grid](*args, **kwargs)

        return launch


@pytest.mark.triton
@pytest.mark.parametrize("fast_trig", [True, False])
def test_explicit_intensity_kernel_options_reach_kernels(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    fast_trig: bool,
) -> None:
    """Passed kernel options set the trig mode and block arguments for both kernels."""
    _fresh_intensity_defaults(monkeypatch)
    _structure, zm, intt, _chit = _gpu_problem(data_dir, n_samples=16)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(_clone_zm(zm)), backend="reference"
    ).detach()
    blocks = (32, 8, 64, 4) if fast_trig else (16, 8, 32, 2)
    options = ti.resolve_intensity_kernel_options(fast_trig=fast_trig, blocks=blocks)
    forward_calls: list[dict[str, Any]] = []
    backward_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ti,
        "_fallback_forward_kernel",
        _KernelRecorder(ti._fallback_forward_kernel, forward_calls),
    )
    monkeypatch.setattr(
        ti,
        "_fallback_backward_kernel",
        _KernelRecorder(ti._fallback_backward_kernel, backward_calls),
    )
    weights = _nonuniform_weights(
        (coords.shape[0], int(intt["hkl"].shape[1])), coords.device
    )
    fused_leaf = coords.detach().clone().requires_grad_(True)
    fused = ti.calculate_fallback_intensities(
        fused_leaf,
        intt["hkl"],
        intt["intensity_calc_prefix_fs"],
        intt["affine_matrices"],
        bool(intt["centrosymmetric"]),
        kernel_options=options,
    )
    fused_grad = torch.autograd.grad((fused * weights).sum(), fused_leaf)[0]

    assert forward_calls and backward_calls
    assert forward_calls[0]["FAST_TRIG"] is fast_trig
    assert (forward_calls[0]["BLOCK_S"], forward_calls[0]["BLOCK_R"]) == blocks[:2]
    assert backward_calls[0]["FAST_TRIG"] is fast_trig
    assert (backward_calls[0]["BLOCK_S"], backward_calls[0]["BLOCK_A"]) == blocks[2:]

    reference_leaf = coords.detach().clone().requires_grad_(True)
    reference = intensities.calculate_intensities(
        _intensity_inputs(intt), reference_leaf, backend="reference"
    )
    reference_grad = torch.autograd.grad((reference * weights).sum(), reference_leaf)[0]
    assert _rel_max(fused.detach(), reference.detach()) <= 2e-4
    assert _rel_max(fused_grad, reference_grad) <= 1e-5


@pytest.mark.triton
def test_geometry_triton_block_s_reaches_fused_chain(data_dir: Path) -> None:
    """A non-default triton_block_s reaches the fused geometry path and preserves results."""
    _structure, zm, _intt, _chit = _gpu_problem(data_dir, n_samples=32, dataset="verap")
    with pytest.raises(backends.BackendUnavailableError, match="power of two"):
        geometry.asymmetric_coords(
            _geometry_inputs(_clone_zm(zm)), backend="fused", triton_block_s=3
        )
    fused_zm = _clone_zm(zm)
    reference_zm = _clone_zm(zm)
    fused = geometry.asymmetric_coords(
        _geometry_inputs(fused_zm), backend="fused", triton_block_s=32
    )
    reference = geometry.asymmetric_coords(
        _geometry_inputs(reference_zm), backend="reference"
    )
    assert _rel_max(fused, reference) <= 1e-5
    weights = _nonuniform_weights(tuple(fused.shape), fused.device)
    (fused * weights).sum().backward()
    (reference * weights).sum().backward()
    assert _rel_max(fused_zm["external"].grad, reference_zm["external"].grad) <= 5e-5
    assert _rel_max(fused_zm["internal"].grad, reference_zm["internal"].grad) <= 5e-5


def test_restraint_wrapper_rejects_non_power_of_two_block_sizes() -> None:
    """The restraint backend wrapper rejects block sizes Triton cannot tile."""
    restraint_triton = pytest.importorskip("gallop.core.backends.restraints_triton")
    with pytest.raises(restraint_triton.Unsupported, match="power of two"):
        restraint_triton.calculate_restraint_penalties(
            torch.zeros((1, 1, 3)),
            None,  # type: ignore[arg-type]
            block_s=3,
        )
