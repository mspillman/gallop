"""Argument helpers for validation tools consuming :class:`ChisqdInputs`.

These wrappers keep benchmark and baseline scripts concise while forwarding
explicit typed fields to the core geometry, intensity and chi-squared
functions.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from torch import Tensor

from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs, geometry, intensities


def geometry_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
    *,
    atom_major: bool = False,
    backend: str | None = None,
    triton_block_s: int = 128,
) -> Tensor:
    """Run the geometry stage for a typed input container."""
    return geometry.asymmetric_coords(
        inputs,
        atom_major=atom_major,
        backend=backend,
        triton_block_s=triton_block_s,
    )


def intensities_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
    asymmetric_frac_coords: Tensor,
    *,
    coords_sample_major: bool = True,
    backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
) -> Tensor:
    """Run the intensity stage for a typed input container."""
    return intensities.calculate_intensities(
        inputs,
        asymmetric_frac_coords,
        coords_sample_major=coords_sample_major,
        backend=backend,
        allow_compile=allow_compile,
        compile_mode=compile_mode,
    )


def intensity_chisqd(
    inputs: chisqd_inputs.ChisqdInputs, calculated_intensities: Tensor
) -> Tensor:
    """Calculate intensity chi-squared for a typed input container."""
    return chisqd_core.calc_int_chisqd(
        calculated_intensities,
        inverse_covariance_matrix=inputs.inv_cov,
        observed_intensities=inputs.observed,
        chisqd_scale_sum_1_1=inputs.chisqd_scale_sum_1_1,
    )


def chisqd_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
    *,
    profile: dict[str, Any] | None = None,
    backend: str | None = None,
    geometry_backend: str | None = None,
    intensities_backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
    triton_block_s: int = 128,
) -> Tensor:
    """Calculate chi-squared from a typed input container."""
    return chisqd_core.get_chisqd(
        inputs,
        profile=profile,
        backend=backend,
        geometry_backend=geometry_backend,
        intensities_backend=intensities_backend,
        allow_compile=allow_compile,
        compile_mode=compile_mode,
        triton_block_s=triton_block_s,
    )


def clone_coordinates(
    inputs: chisqd_inputs.ChisqdInputs, *, requires_grad: bool = True
) -> chisqd_inputs.ChisqdInputs:
    """Return an input container with detached cloned coordinate leaves."""
    if inputs.external is None or inputs.internal is None:
        raise ValueError("cloning coordinates requires external and internal tensors")
    return replace(
        inputs,
        external=inputs.external.detach().clone().requires_grad_(requires_grad),
        internal=inputs.internal.detach().clone().requires_grad_(requires_grad),
    )
