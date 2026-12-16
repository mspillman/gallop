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
    """Run the geometry stage for a typed input bundle."""
    if inputs.external is None or inputs.internal is None:
        raise ValueError("geometry requires external and internal coordinates")
    return geometry.asymmetric_coords(
        external=inputs.external,
        internal=inputs.internal,
        position=list(inputs.position),
        rotation=list(inputs.rotation),
        torsion=list(inputs.torsion),
        initial_D2=list(inputs.initial_D2),
        zmatrices_degrees_of_freedom=list(inputs.zmatrices_degrees_of_freedom),
        bond_connection=list(inputs.bond_connection),
        angle_connection=list(inputs.angle_connection),
        torsion_connection=list(inputs.torsion_connection),
        torsion_refinable_indices=list(inputs.torsion_refinable_indices),
        lattice_inv_matrix=inputs.lattice_inv,
        init_cart_coords=list(inputs.init_cart_coords),  # type: ignore[arg-type]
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
    """Run the intensity stage for a typed input bundle."""
    return intensities.calculate_intensities(
        asymmetric_frac_coords,
        hkl=inputs.hkl,
        intensity_calc_prefix_fs=inputs.prefix_full,
        intensity_calc_prefix_fs_asymmetric=inputs.prefix_asym,
        nsamples_ones=inputs.nsamples_ones,
        affine_matrices=inputs.affine,
        centrosymmetric=inputs.centrosymmetric,
        space_group_number=inputs.space_group_number,
        coords_sample_major=coords_sample_major,
        backend=backend,
        allow_compile=allow_compile,
        compile_mode=compile_mode,
    )


def intensity_chisqd(
    inputs: chisqd_inputs.ChisqdInputs, calculated_intensities: Tensor
) -> Tensor:
    """Calculate intensity chi-squared for a typed input bundle."""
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
    """Calculate chi-squared from a typed input bundle."""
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
    """Return a bundle with detached cloned coordinate leaves."""
    if inputs.external is None or inputs.internal is None:
        raise ValueError("cloning coordinates requires external and internal tensors")
    return replace(
        inputs,
        external=inputs.external.detach().clone().requires_grad_(requires_grad),
        internal=inputs.internal.detach().clone().requires_grad_(requires_grad),
    )
