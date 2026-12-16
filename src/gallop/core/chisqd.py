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


def get_chisqd(
    zm: dict[str, Any],
    int_tensors: dict[str, Any],
    chisqd_tensors: dict[str, Any],
    profile: dict[str, Any] | None = None,
    backend: str | None = None,
    geometry_backend: str | None = None,
    intensities_backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
    triton_block_s: int = 128,
) -> Tensor:
    """
    Convenience function to get chisqd directly from external/internal rather
    than performing the three steps required:
    1. coords, 2. intensities, 3. chisqd

    The required arguments are produced and packaged into a dictionary by the
    gallop.core.chisqd_inputs code

    Args:
        zm (dict) : A dictionary containing the following tensors:
            external (Tensor): The external degrees of freedom
            internal (Tensor): The internal degrees of freedom
            position (list): List of tensors with the indices of the positional
                degrees of freedom (dtype=torch.long)
            rotation (list): List of tensors with the indices of the rotational
                degrees of freedom (dtype=torch.long)
            torsion (list): List of tensors with the indices of the torsional
                degrees of freedom (dtype=torch.long)
            initial_D2 (list): List of tensors of the initial_D2 matrices for
                each ZM with >0 internal DOFs
            zmatrices_degrees_of_freedom (list): List of ints of the total
                number of degrees of freedom for each Z-matrix
            bond_connection (list): List of tensors with the indices of the
                bonded atoms obtained from the ZMs. Only for ZMs with > 0
                torsions. (dtype=torch.long)
            angle_connection (list): List of tensors with the indices of the
                angle atoms obtained from the ZMs. Only for ZMs with > 0
                torsions. (dtype=torch.long)
            torsion_connection (list): List of tensors with the indices of the
                torsion atoms obtained from the ZMs. Only for ZMs with > 0
                torsions. (dtype=torch.long)
            torsion_refinable_indices (list): List of tensors with the indices
                of the refinable torsion angles obtained from the ZMs. Only for
                ZMs with > 0 torsions. (dtype=torch.long)
        int_tensors (dict) : A dictionary containing the following tensors:
            lattice_inv_matrix (Tensor): Inverse of the lattice matrix
                representation to convert Cartesian -> fractional coords
            init_cart_coords (list): List of tensors with Cartesian coordinates
                of rigid bodies (dtype=torch.long)
            hkl (Tensor): The Miller indices of the reflections
            intensity_calc_prefix_fs (Tensor): The atomic scattering factors,
                occus and Debye-Waller factors (optional) for all atoms in the
                unit cell
            intensity_calc_prefix_fs_asymmetric (Tensor): The atomic scattering
                factors, occus and Debye-Waller factors (optional) for atoms in
                the asymmetric unit.
            nsamples_ones (Tensor): A tensor of shape (n_samples, n_atoms, 1)
                that is required for the fall-back method of intensity
                calculation
            affine_matrices (Tensor): A set of N 4x4 matrices obtained from the
                space group used in the fall-back method of intensity
                calculation, where N is the number of symmetry equivalent
                positions in the unit cell.
            centrosymmetric (bool): True if the space group is centrosymmetric
            space_group_number (int): The number of the space group
        chisqd_tensors (dict) : A dictionary containing the following tensors:
            observed_intensities (Tensor): The observed intensities obtained
                from a Pawley fit
            chisqd_scale_sum_1_1 (Tensor): Pre-calculated term used in a scaling
                factor in chisqd calculation
            inverse_covariance_matrix (Tensor): The inverse_covariance_matrix
                obtained from the Pawley fit

    Returns:
        Tensor: The chisqd values corresponding to the n_samples
    """
    geometry_choice = geometry_backend if geometry_backend is not None else backend
    intensity_choice = (
        intensities_backend if intensities_backend is not None else backend
    )
    if profile is None:
        # Fused fast path: ask the ZM->Cart chain for the (n_atoms, 3, n_samples)
        # layout the fused intensity kernels consume directly, which also saves
        # two permute+contiguous copies per call (and makes the chain's output
        # stores coalesced). If either fused path is unavailable, fall back to
        # the reference-compatible sample-major flow.
        try:
            asymmetric_frac_coords = geometry.asymmetric_coords(
                **zm,
                atom_major=True,
                backend=geometry_choice,
                triton_block_s=triton_block_s,
            )
            calculated_intensities = intensities.calculate_intensities(
                asymmetric_frac_coords,
                coords_sample_major=False,
                backend=intensity_choice,
                allow_compile=allow_compile,
                compile_mode=compile_mode,
                **int_tensors,
            )
        except NotImplementedError:
            asymmetric_frac_coords = geometry.asymmetric_coords(
                **zm, backend=geometry_choice, triton_block_s=triton_block_s
            )
            calculated_intensities = intensities.calculate_intensities(
                asymmetric_frac_coords,
                backend=intensity_choice,
                allow_compile=allow_compile,
                compile_mode=compile_mode,
                **int_tensors,
            )
    else:
        asymmetric_frac_coords = geometry.asymmetric_coords(
            **zm, backend=geometry_choice, triton_block_s=triton_block_s
        )

        calculated_intensities = intensities.calculate_intensities(
            asymmetric_frac_coords,
            backend=intensity_choice,
            allow_compile=allow_compile,
            compile_mode=compile_mode,
            **int_tensors,
        )
    if profile is not None:
        chisqd = calc_prof_chisqd(calculated_intensities, **profile)
    else:
        chisqd = calc_int_chisqd(calculated_intensities, **chisqd_tensors)

    return chisqd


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
    tensors = chisqd_inputs.get_all_required_tensors(
        Crystal,
        device=device,
        dtype=dtype,
        n_reflections=n_reflections,
        verbose=False,
        include_dw_factors=include_dw_factors,
        from_CIF=True,
    )

    calculated_intensities = intensities.calculate_intensities(
        backend=backend,
        allow_compile=allow_compile,
        compile_mode=compile_mode,
        **tensors["int_tensors"],
    )

    chisqd = calc_int_chisqd(calculated_intensities, **tensors["chisqd_tensors"])

    del tensors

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
