# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Provides functions for calculating chi-squared given a set of external and
internal degrees of freedom.
"""

import logging
from typing import Any

import numpy as np
import torch
from torch import Tensor

import gallop.core.intensities as intensities
import gallop.core.geometry as geometry
import gallop.core.chisqd_inputs as chisqd_inputs

logger = logging.getLogger(__name__)


@torch.jit.script
def _calc_int_chisqd_reference(
    calculated_intensities: Tensor,
    inverse_covariance_matrix: Tensor,
    observed_intensities: Tensor,
    chisqd_scale_sum_1_1: Tensor,
) -> Tensor:
    """
    Given sets of calculated intensities, the Pawley-derived inverse covariance
    matrix, and the extracted observed intensities, calculate intensity chisqd
    according to the equation described by David et al.

    Args:
        calculated_intensities (Tensor): Tensor of shape (n_samples, n_peaks)
            containing the calculated intensity of each hkl
        inverse_covariance_matrix (Tensor): Tensor of shape (n_peaks, n_peaks)
            obtained from the Pawley fit of the diffraction data
        observed_intensities (Tensor): Tensor of shape (n_peaks,) - observed
            intensities obtained by Pawley fit
        chisqd_scale_sum_1_1 (Tensor): Pre-calculated first term of the scaling factor,
            equivalent to:
            torch.mv(inverse_covariance_matrix, observed_intensities)

    Returns:
        Tensor: the chisqd value for each calculated pattern
    """
    sum_1_2 = torch.einsum("ij,j->i", calculated_intensities, chisqd_scale_sum_1_1)

    # sum_2_1 = torch.einsum("ij,kj->ki",inverse_covariance_matrix,
    #                                    calculated_intensities)
    # sum_2_2 = torch.einsum("ij,ij->i",calculated_intensities,sum_2_1)
    sum_2_2 = torch.einsum(
        "ij,jk,ik->i",
        calculated_intensities,
        inverse_covariance_matrix,
        calculated_intensities,
    )

    # Scaling factor for calculated intensities.
    scale = (sum_1_2 / sum_2_2).reshape(-1, 1)

    # Difference between observed and scaled calculated intensities
    # diff = observed_intensities.repeat(calculated_intensities.shape[0],1)\
    #        - (calculated_intensities*scale)
    diff = observed_intensities.view(1, observed_intensities.shape[0]) - (
        scale * calculated_intensities
    )

    # Finally calculate chisqd - d.A.d
    # chi_1 = torch.einsum("ij,kj->ki",inverse_covariance_matrix,diff) # A.d
    # chisqd = torch.einsum("ij,ij->i",diff,chi_1) # d.(A.d)
    chisqd = torch.einsum("ij,jk,ik->i", diff, inverse_covariance_matrix, diff)
    return chisqd / (calculated_intensities.shape[1] - 2)


_PROFILE_IDENTITY_ANNOUNCED = False


class _ProfChisqdIdentity(torch.autograd.Function):
    """Profile chisqd via dataset constants, without materialising the profiles.

    Exact rewrite of
        P = I @ B;  s = k / sum(P);  chisqd = sum(w (sP - obs)^2) / (n_pts-2)
    using M = B diag(w) B^T, b = B 1, c = B (w*obs), D = sum(w obs^2):
        S = I b, C = I c, A = I M I^T, s = k/S
        chisqd = (s^2 A - 2 s C + D) / (n_pts-2)
    The backward needs no saved profiles, only another (N x n_refl^2) GEMM.
    """

    @staticmethod
    def forward(
        ctx: Any,
        I: Tensor,
        M: Tensor,
        b: Tensor,
        c: Tensor,
        D: Tensor,
        k: Tensor,
        n_points: int,
    ) -> Tensor:
        """Evaluate profile chi-squared from precomputed dataset constants and save intermediates."""
        S = I @ b
        C = I @ c
        A = ((I @ M) * I).sum(dim=1)
        s = k / S
        chisqd = (s * s * A - 2.0 * s * C + D) / (n_points - 2)
        ctx.save_for_backward(I, M, b, c, S, A, C, k)
        ctx.n_points = int(n_points)
        return chisqd

    @staticmethod
    def backward(
        ctx: Any, g: Tensor
    ) -> tuple[Tensor, None, None, None, None, None, None]:
        """Propagate gradients of the profile chi-squared identity with respect to calculated intensities."""
        I, M, b, c, S, A, C, k = ctx.saved_tensors
        n = ctx.n_points
        s = k / S
        dA = g * s * s / (n - 2)
        dC = g * (-2.0 * s) / (n - 2)
        dS = g * (2.0 * s * A - 2.0 * C) / (n - 2) * (-s / S)
        dI = dS[:, None] * b + dC[:, None] * c + 2.0 * dA[:, None] * (I @ M)
        return dI, None, None, None, None, None, None


def calc_prof_chisqd(
    calculated_intensities: Tensor,
    baseline_peaks: Tensor,
    scale_numerator: Tensor,
    weights: Tensor,
    profile: Tensor,
    M: Tensor | None = None,
    b: Tensor | None = None,
    c: Tensor | None = None,
    D: Tensor | None = None,
    n_points: int | None = None,
) -> Tensor:
    """
    Calculates profile chisquared from a set of calculated intensities, and baseline peaks derived
    from a DASH Pawley PIK file.

    Args:
        calculated_intensities (PyTorch Tensor): Intensities calculated during SDPD with GALLOP
                                                    Shape (n_particles, n_intensities)
        baseline_peaks (PyTorch Tensor):         Baseline peaks extracted from the DASH PIK file
                                                    Shape (n_intensities, n_points)
        scale_numerator (PyTorch Tensor):        Sum of the observed intensities for all points
                                                    Shape (1,)
        weights (PyTorch Tensor):                Tensor of (1/esd)**2 values, Precalculated to
                                                    save time. Shape (n_points,).
        profile (PyTorch Tensor):                Tensor of the PIK profile, Shape (n_points, 3)

    Returns:
        PyTorch Tensor: A tensor with shape (n_particles,) containing the profile
                        chi-square values
    """
    global _PROFILE_IDENTITY_ANNOUNCED
    if M is not None and b is not None and c is not None and D is not None:
        if not _PROFILE_IDENTITY_ANNOUNCED:
            _PROFILE_IDENTITY_ANNOUNCED = True
            logger.info("using the profile chisqd algebraic identity")
        return _ProfChisqdIdentity.apply(
            calculated_intensities,
            M,
            b,
            c,
            D,
            scale_numerator,
            int(n_points if n_points is not None else profile.shape[0]),
        )

    # Calculate the profiles by matrix multiplication
    calc_profiles = calculated_intensities @ baseline_peaks

    # Calculate the scaling factors for the calculated profiles
    scale_denominator = calc_profiles.sum(dim=1).unsqueeze(1)
    scale = scale_numerator / scale_denominator

    # The "-2" in the denominator is because DASH refines two background terms
    # during the Pawley refinement by default
    prof_chisquared = (
        (weights * ((scale * calc_profiles - profile[:, 1]) ** 2))
        .sum(dim=1)
        .reshape(-1, 1)
        / (profile.shape[0] - 2)
    ).squeeze(1)
    return prof_chisquared


def _geometry_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
    *,
    atom_major: bool = False,
    backend: str | None = None,
    triton_block_s: int = 128,
) -> Tensor:
    """Run the geometry stage from a typed chisqd input bundle."""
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
        init_cart_coords=list(inputs.init_cart_coords),
        atom_major=atom_major,
        backend=backend,
        triton_block_s=triton_block_s,
    )


def _intensities_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
    asymmetric_frac_coords: Tensor,
    *,
    coords_sample_major: bool = True,
    backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
) -> Tensor:
    """Run the intensity stage from a typed chisqd input bundle."""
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


def _intensity_chisqd_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
    calculated_intensities: Tensor,
) -> Tensor:
    """Calculate intensity chi-squared from a typed input bundle."""
    return calc_int_chisqd(
        calculated_intensities,
        inverse_covariance_matrix=inputs.inv_cov,
        observed_intensities=inputs.observed,
        chisqd_scale_sum_1_1=inputs.chisqd_scale_sum_1_1,
    )


def get_chisqd(
    inputs: chisqd_inputs.ChisqdInputs,
    profile: dict[str, Any] | None = None,
    backend: str | None = None,
    geometry_backend: str | None = None,
    intensities_backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
    triton_block_s: int = 128,
) -> Tensor:
    """Calculate chi-squared from a frozen :class:`ChisqdInputs` bundle.

    Runs geometry, intensity and chi-squared evaluation in sequence, choosing an
    explicit geometry/intensity backend override when supplied.

    Args:
        inputs: Frozen tensor bundle produced by
            :func:`gallop.core.chisqd_inputs.build_chisqd_inputs`.
        profile: Optional profile tensors/constants for profile chi-squared;
            when omitted intensity chi-squared is evaluated.
        backend: Convenience backend override applied to both stages.
        geometry_backend: Optional geometry backend override.
        intensities_backend: Optional intensity backend override.
        allow_compile: Whether the compile intensity tier may be used.
        compile_mode: ``torch.compile`` mode forwarded to intensities.
        triton_block_s: Block size for the fused Triton geometry kernel.

    Returns:
        Tensor of chi-squared values with one entry per sample.
    """
    geometry_choice = geometry_backend if geometry_backend is not None else backend
    intensity_choice = (
        intensities_backend if intensities_backend is not None else backend
    )
    if profile is None:
        try:
            asymmetric_frac_coords = _geometry_from_inputs(
                inputs,
                atom_major=True,
                backend=geometry_choice,
                triton_block_s=triton_block_s,
            )
            calculated_intensities = _intensities_from_inputs(
                inputs,
                asymmetric_frac_coords,
                coords_sample_major=False,
                backend=intensity_choice,
                allow_compile=allow_compile,
                compile_mode=compile_mode,
            )
        except NotImplementedError:
            asymmetric_frac_coords = _geometry_from_inputs(
                inputs,
                backend=geometry_choice,
                triton_block_s=triton_block_s,
            )
            calculated_intensities = _intensities_from_inputs(
                inputs,
                asymmetric_frac_coords,
                backend=intensity_choice,
                allow_compile=allow_compile,
                compile_mode=compile_mode,
            )
    else:
        asymmetric_frac_coords = _geometry_from_inputs(
            inputs,
            backend=geometry_choice,
            triton_block_s=triton_block_s,
        )
        calculated_intensities = _intensities_from_inputs(
            inputs,
            asymmetric_frac_coords,
            backend=intensity_choice,
            allow_compile=allow_compile,
            compile_mode=compile_mode,
        )
    if profile is not None:
        return calc_prof_chisqd(calculated_intensities, **profile)
    return _intensity_chisqd_from_inputs(inputs, calculated_intensities)


def get_chisqd_from_cif(
    Crystal: Any,
    n_reflections: int | None = None,
    include_dw_factors: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
) -> np.ndarray:
    """
    Read in a CIF and calculate the chisqd value given the data in the Crystal
    object.

    Args:
        Crystal (class): GALLOP Crystal object with the hkls, observed
            intensities and inverse covariance matrix present.
        n_reflections (int, optional): If None, uses all available reflections
            for the chisqd calculation. Defaults to None.
        include_dw_factors (bool, optional): Include Debye-Waller factors in
            the intensity calculation. Defaults to True.
        dtype (torch dtype, optional): The data type to use.
            Defaults to torch.float32.
        device (torch device, optional): Where to run the calculations.
            If None, checks to see if a GPU is present and runs on it if so.
            Defaults to None.

    Returns:
        numpy array: The chisqd value obtained from the CIF
    """
    inputs = chisqd_inputs.build_chisqd_inputs(
        Crystal,
        device=device,
        dtype=dtype,
        n_reflections=n_reflections,
        verbose=False,
        include_dw_factors=include_dw_factors,
        requires_grad=False,
        from_CIF=True,
    )
    if inputs.asymmetric_frac_coords is None:
        raise ValueError("CIF inputs did not produce asymmetric coordinates")
    calculated_intensities = _intensities_from_inputs(
        inputs,
        inputs.asymmetric_frac_coords,
        backend=backend,
        allow_compile=allow_compile,
        compile_mode=compile_mode,
    )
    chisqd = _intensity_chisqd_from_inputs(inputs, calculated_intensities)
    return chisqd.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Intensity chi-squared evaluated directly from the quadratic form without
# forming the residual difference vector:
#
#     d = obs - s*X
#     d^T A d = obs^T A obs  -  2 s (obs^T A X)  +  s^2 (X^T A X)
#
# Both (obs^T A X) and (X^T A X) are already available as sum_1_2 and sum_2_2,
# and obs^T A obs = obs . (A obs) = obs . chisqd_scale_sum_1_1 is a scalar. So
# the second (N,n)@(n,n) GEMM disappears along with the (N,n) diff tensor. For
# the symmetric covariance matrix A (A = A^T), sum_1_2 = X^T A obs equals
# obs^T A X; the identity assumes that symmetry, as the covariance matrix in
# GALLOP is symmetric.
# ---------------------------------------------------------------------------
# NOTE: deliberately NOT torch.jit.script'ed. The body is pure cuBLAS GEMM/GEMV
# plus elementwise ops, which TorchScript does not fuse on CUDA - the wrapper
# only added dispatch overhead. The TorchScript reference form remains private
# for numerical-oracle tests.
def _calc_int_chisqd_identity(
    calculated_intensities: Tensor,
    inverse_covariance_matrix: Tensor,
    observed_intensities: Tensor,
    chisqd_scale_sum_1_1: Tensor,
) -> Tensor:
    """Evaluate intensity chi-squared via the algebraically rearranged quadratic form."""
    sum_1_2 = torch.einsum("ij,j->i", calculated_intensities, chisqd_scale_sum_1_1)
    sum_2_2 = (
        torch.mm(calculated_intensities, inverse_covariance_matrix)
        * calculated_intensities
    ).sum(dim=1)
    scale = sum_1_2 / sum_2_2
    const = torch.dot(observed_intensities, chisqd_scale_sum_1_1)
    chisqd = const - 2.0 * scale * sum_1_2 + scale * scale * sum_2_2
    return chisqd / (calculated_intensities.shape[1] - 2)


def calc_int_chisqd(
    calculated_intensities: Tensor,
    inverse_covariance_matrix: Tensor,
    observed_intensities: Tensor,
    chisqd_scale_sum_1_1: Tensor,
) -> Tensor:
    """Calculate intensity chi-squared (David et al.) using the canonical identity form."""
    return _calc_int_chisqd_identity(
        calculated_intensities,
        inverse_covariance_matrix,
        observed_intensities,
        chisqd_scale_sum_1_1,
    )
