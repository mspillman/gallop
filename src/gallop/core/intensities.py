# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Calculates PXRD intensities given fractional atomic coordinates.
"""

import logging

import torch
from torch import Tensor
import gallop.core.backends.selector as backends
import gallop.core.chisqd_inputs as chisqd_inputs

logger = logging.getLogger(__name__)

# Not PEP8 compliant in most of the file but it's been formatted to try to be
# readable


def get_symmetry_equivalent_points(
    frac_coords: Tensor, nsamples_ones: Tensor, affine_matrices: Tensor
) -> Tensor:
    """
    This code is a generic way to find all symmetry related positions in the
    unit cell from the affine-matrices of the space group. There are faster ways
    to generate intensities for some space groups, but these need to be coded
    separately. This function works in the generic case.

    Args:
        frac_coords (Tensor): Fractional coordinates for the asymmetric unit,
            with shape N_samples, Number of atoms in asymmetric unit, 3
        nsamples_ones (Tensor): A tensor filled with 1s, of shape:
            N_samples, Number of atoms in asymmetric unit, 1
        affine_matrices (Tensor): The affine matrices for the space group

    Returns:
        Tensor: The coordinates of all atoms in the unit cell. Tensor with shape
            N_samples, Number of atoms in unit cell, 3
    """

    wxyz = torch.cat((frac_coords, nsamples_ones), dim=-1)
    frac_all = torch.einsum("bij,nkj->nbik", wxyz, affine_matrices)[:, :, :, :3]
    n_samples = frac_coords.shape[0]
    n_atoms = frac_coords.shape[1] * affine_matrices.shape[0]
    return frac_all.permute(1, 0, 2, 3).reshape(n_samples, n_atoms, 3)


def intensities_from_full_cell_contents(
    frac_all: Tensor,
    hkl: Tensor,
    intensity_calc_prefix_fs: Tensor,
    centrosymmetric: bool,
) -> Tensor:
    """
    Fall back generic method for intensity calculation if the space group is not
    included in calculate_intensities

    Args:
        frac_all (Tensor): Coordinates of all atoms in the unit cell
        hkl (Tensor): Miller indices
        intensity_calc_prefix_fs (Tensor): atomic scattering factors etc
        centrosymmetric (bool): True only when the space group has an
            origin-centered inversion (integral inversion translation modulo
            the unit cell), which makes the full-cell sine sum vanish
            identically.  Fractional-translation origin choices must pass
            False so both cosine and sine terms contribute.

    Returns:
        Tensor: Calculated intensities
    """
    pi = 3.141592653589793
    hxkylz = 2.0 * pi * torch.einsum("ji,klj->kil", hkl, frac_all)
    Asqd = (
        torch.einsum("ij,bij->bij", intensity_calc_prefix_fs, torch.cos(hxkylz)).sum(
            dim=2
        )
        ** 2
    )
    if centrosymmetric:
        return Asqd
    else:
        Bsqd = (
            torch.einsum(
                "ij,bij->bij", intensity_calc_prefix_fs, torch.sin(hxkylz)
            ).sum(dim=2)
            ** 2
        )
        return Asqd + Bsqd


def _intensities_from_symmetry_expansion(
    asymmetric_frac_coords: Tensor,
    hkl: Tensor,
    intensity_calc_prefix_fs: Tensor,
    nsamples_ones: Tensor,
    affine_matrices: Tensor,
    centrosymmetric: bool,
) -> Tensor:
    """Expand the asymmetric unit and evaluate intensities from the full cell.

    Args:
        asymmetric_frac_coords: Asymmetric-unit fractional coordinates.
        hkl: Miller indices of the observed reflections.
        intensity_calc_prefix_fs: Full-cell scattering prefix.
        nsamples_ones: Ones tensor used to append homogeneous coordinates.
        affine_matrices: Setting-specific space-group affine matrices.
        centrosymmetric: Whether inversion is centered on the origin modulo
            lattice translations, so the sine structure-factor sum is zero.

    Returns:
        Calculated intensities of shape ``(n_samples, n_reflections)``.
    """
    frac_all = get_symmetry_equivalent_points(
        asymmetric_frac_coords, nsamples_ones, affine_matrices
    )
    return intensities_from_full_cell_contents(
        frac_all, hkl, intensity_calc_prefix_fs, centrosymmetric
    )


def _calculate_intensities_body(
    asymmetric_frac_coords: Tensor,
    hkl: Tensor,
    intensity_calc_prefix_fs: Tensor,
    intensity_calc_prefix_fs_asymmetric: Tensor,
    nsamples_ones: Tensor,
    affine_matrices: Tensor,
    centrosymmetric: bool,
    space_group_number: int,
    use_dedicated_branch: bool = True,
) -> Tensor:
    """
    Calculate the intensities for a set of Miller indices and atomic fractional
    coordinates. For some space groups, an equation taken from the International
    Tables of Crystallography has been used to allow the structure factors to be
    determined directly from the contents of the asymmetric unit.
    If this equation has not been added to the code, then the fall-back method
    is to generate the equivalent positions within the unit cell, and then
    determine the structure factors using the general P1 equation (or P-1 if
    centrosymmetric). Note: equations taken from international tables may not
    be faster or use less memory than the fallback method - testing is advised!

    Args:
        asymmetric_frac_coords (Tensor): The fractional coordinates of the atoms
            in the asymmetric unit
        hkl (Tensor): The hkl Miller indices of the observed reflections
        intensity_calc_prefix_fs (Tensor): The atomic scattering factors,
            occupancies and DW-factors of all atoms in the unit cell.
            Only used in fallback method, generated with a Crystal object.
        intensity_calc_prefix_fs_asymmetric (Tensor): The atomic scattering
            factors, occupancies and DW-factors of atoms in the asymmetric unit.
            Generated with a Crystal object.
        nsamples_ones (Tensor): a tensor of ones, with the
            shape(nsamples, natoms, 1). Only used in fallback method
        affine_matrices (Tensor): Tensor of affine matrices obtained from
            pymatgen. Only used in fallback method
        centrosymmetric (bool): True if the space group has an origin-centered
            inversion (integral translation modulo the unit cell), so the
            full-cell sine sum vanishes; False otherwise.
        space_group_number (integer): The space group number for the current
            crystal
        use_dedicated_branch (bool): Whether the dedicated standard-setting
            equations for ``space_group_number`` may be used. Non-standard
            settings skip the branch table and expand through ``affine_matrices``.

    Returns:
        intensities: A tensor of shape (n_samples, n_reflections) containing
                    the calculated intensities for all hkl's.
    """
    pi = 3.141592653589793
    peaks = hkl.shape[1]
    if not use_dedicated_branch:
        return _intensities_from_symmetry_expansion(
            asymmetric_frac_coords,
            hkl,
            intensity_calc_prefix_fs,
            nsamples_ones,
            affine_matrices,
            centrosymmetric,
        )
    if space_group_number == 1:
        # P1
        hxkylz = 2 * pi * torch.einsum("ji,klj->kil", hkl, asymmetric_frac_coords)
        Asqd = (
            torch.einsum(
                "ij,bij->bij", intensity_calc_prefix_fs_asymmetric, torch.cos(hxkylz)
            ).sum(dim=2)
            ** 2
        )
        Bsqd = (
            torch.einsum(
                "ij,bij->bij", intensity_calc_prefix_fs_asymmetric, torch.sin(hxkylz)
            ).sum(dim=2)
            ** 2
        )
        # (a + ib) * (a - ib) = a^2 + b^2
        intensities = Asqd + Bsqd

    elif space_group_number == 2:
        # P-1
        hxkylz = 2 * pi * torch.einsum("ji,klj->kil", hkl, asymmetric_frac_coords)
        A = 2 * torch.cos(hxkylz)
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 3:
        # P2
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
            )
        )
        ky = 2 * pi * torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])

        chl = torch.cos(hl)
        cky = torch.cos(ky)
        sky = torch.sin(ky)

        A = 2 * chl * cky
        B = 2 * chl * sky
        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 4:
        # P21
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + hkl[1].view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - hkl[1].view(1, peaks, 1) / 4
            )
        )

        chl = torch.cos(hl)
        cky = torch.cos(ky)
        sky = torch.sin(ky)

        A = 2 * chl * cky
        B = 2 * chl * sky

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 5:
        # C2
        # This expression is simpler and quicker than the style used
        # in the other space groups. For reference, it would be:
        # A = 4 * cos(2pi (h+k/4))*cos(2pi(hx+lz))*cos(2piky)
        # B = 4 * cos(2pi (h+k/4))*cos(2pi(hx+lz))*sin(2piky)
        # This would require a minimum of 4 x trig functions to determine
        # whereas the following only requires 3.
        chl = torch.cos(
            2.0
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
            )
        )
        ky = 2 * pi * torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])

        A = 4 * chl * torch.cos(ky)
        B = 4 * chl * torch.sin(ky)

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 7:
        # Pc
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + hkl[2].view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - hkl[2].view(1, peaks, 1) / 4
            )
        )

        chl = torch.cos(hl)
        shl = torch.sin(hl)
        cky = torch.cos(ky)
        A = 2 * chl * cky
        B = 2 * shl * cky

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 9:
        # Cc
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + hkl[2].view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - hkl[2].view(1, peaks, 1) / 4
            )
        )
        hk = (2 * pi * (hkl[0] + hkl[1]) / 4).view(1, peaks, 1)

        chl = torch.cos(hl)
        shl = torch.sin(hl)
        cky = torch.cos(ky)
        c_sqd_hk = torch.cos(hk) ** 2
        A = 4 * c_sqd_hk * chl * cky
        B = 4 * c_sqd_hk * shl * cky

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 11:
        # P21/m
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + hkl[1].view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - hkl[1].view(1, peaks, 1) / 4
            )
        )

        A = 4 * torch.cos(hl) * torch.cos(ky)
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 12:
        # C2/m
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
            )
        )
        ky = (
            2
            * pi
            * (torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1]))
        )
        hk = (2 * pi * (hkl[0] + hkl[1]) / 4).view(1, peaks, 1)
        c_sqd_hk = torch.cos(hk) ** 2
        A = 8 * c_sqd_hk * torch.cos(hl) * torch.cos(ky)
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 13:
        # P2/c
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + hkl[2].view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - hkl[2].view(1, peaks, 1) / 4
            )
        )
        A = 4 * torch.cos(hl) * torch.cos(ky)
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 14:
        # P21/c
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + (hkl[1] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - (hkl[1] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        A = 4 * torch.cos(hl) * torch.cos(ky)
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 15:
        # C2/c
        hl = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + hkl[2].view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - hkl[2].view(1, peaks, 1) / 4
            )
        )
        # The initial term involving only h and k could be calculated in advance.
        A = 8 * (
            ((torch.cos((2 * pi * (hkl[0] + hkl[1])) / 4)) ** 2).view(1, peaks, 1)
            * torch.cos(hl)
            * torch.cos(ky)
        )

        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 18:
        # P21212
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + (hkl[0] + hkl[1]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - (hkl[0] + hkl[1]).view(1, peaks, 1) / 4
            )
        )
        lz = 2 * pi * torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])

        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)

        shx = torch.sin(hx)
        sky = torch.sin(ky)
        slz = torch.sin(lz)

        A = 4 * chx * cky * clz
        B = -4 * shx * sky * slz

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 19:
        # P212121
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                - (hkl[0] - hkl[1]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - (hkl[1] - hkl[2]).view(1, peaks, 1) / 4
            )
        )
        lz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                - (hkl[2] - hkl[0]).view(1, peaks, 1) / 4
            )
        )

        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)

        shx = torch.sin(hx)
        sky = torch.sin(ky)
        slz = torch.sin(lz)

        A = 4 * chx * cky * clz
        B = -4 * shx * sky * slz

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 29:
        # Pca21
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                - (hkl[0] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                + (hkl[0]).view(1, peaks, 1) / 4
            )
        )
        lz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + (hkl[2]).view(1, peaks, 1) / 4
            )
        )
        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)
        slz = torch.sin(lz)

        A = 4 * chx * cky * clz
        B = 4 * chx * cky * slz

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 33:
        # Pna21
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                - (hkl[0] + hkl[1] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                + (hkl[0] + hkl[1]).view(1, peaks, 1) / 4
            )
        )
        lz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + (hkl[2]).view(1, peaks, 1) / 4
            )
        )
        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)
        slz = torch.sin(lz)

        A = 4 * chx * cky * clz
        B = 4 * chx * cky * slz

        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 60:
        # Pbcn
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + (hkl[0] + hkl[1]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                + (hkl[2]).view(1, peaks, 1) / 4
            )
        )
        lz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                - (hkl[0] + hkl[1] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)

        A = 8 * chx * cky * clz
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 61:
        # Pbca
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                - (hkl[0] - hkl[1]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - (hkl[1] - hkl[2]).view(1, peaks, 1) / 4
            )
        )
        lz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                - (hkl[2] - hkl[0]).view(1, peaks, 1) / 4
            )
        )
        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)

        A = 8 * chx * cky * clz
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 62:
        # Pnma
        hx = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                - (hkl[0] + hkl[1] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        ky = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                + (hkl[1]).view(1, peaks, 1) / 4
            )
        )
        lz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + (hkl[0] + hkl[2]).view(1, peaks, 1) / 4
            )
        )
        chx = torch.cos(hx)
        cky = torch.cos(ky)
        clz = torch.cos(lz)

        A = 8 * chx * cky * clz
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 88:
        # I41/a
        chkl = torch.cos(2 * pi * (hkl[0] + hkl[1] + hkl[2]).view(1, peaks, 1) / 4)
        chxky = torch.cos(
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 1])
                - (hkl[1]).view(1, peaks, 1) / 4
            )
        )
        clz_k = torch.cos(
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + (hkl[1]).view(1, peaks, 1) / 4
            )
        )
        chykx = torch.cos(
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 1])
                - torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 0])
                - (hkl[0]).view(1, peaks, 1) / 4
            )
        )
        clz_h = torch.cos(
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
                + (hkl[0]).view(1, peaks, 1) / 4
            )
        )

        A = 8 * chkl * ((chkl * chxky * clz_k) + (chykx * clz_h))
        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    elif space_group_number == 92:
        hpk = hkl[0] + hkl[1]
        hmk = hkl[0] - hkl[1]
        xpy = asymmetric_frac_coords[:, :, 0] + asymmetric_frac_coords[:, :, 1]
        xmy = asymmetric_frac_coords[:, :, 0] - asymmetric_frac_coords[:, :, 1]
        lz = torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 2])
        l2 = (hkl[2] / 2).view(1, peaks, 1)
        l4 = (hkl[2] / 4).view(1, peaks, 1)
        chk = torch.cos(pi * hpk).view(1, peaks, 1)
        hpkxpy = torch.einsum("i,jk->jik", hpk, xpy)
        hmkxmy = torch.einsum("i,jk->jik", hmk, xmy)
        hpkxmy = torch.einsum("i,jk->jik", hpk, xmy)
        hmkxpy = torch.einsum("i,jk->jik", hmk, xpy)

        A = 4 * (
            torch.cos(pi * hpkxpy)
            * torch.cos(pi * (hmkxmy - l2))
            * torch.cos(2 * pi * (lz + l4))
            + chk
            * torch.cos(pi * (hmkxpy - l2))
            * torch.cos(pi * hpkxmy)
            * torch.cos(2 * pi * lz)
        )
        B = -4 * (
            torch.sin(pi * hpkxpy)
            * torch.sin(pi * (hmkxmy - l2))
            * torch.sin(2 * pi * (lz + l4))
            - chk
            * torch.sin(pi * (hmkxpy - l2))
            * torch.sin(pi * hpkxmy)
            * torch.sin(2 * pi * lz)
        )
        Asqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )
        Bsqd = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, B).sum(
                dim=2
            )
            ** 2
        )
        intensities = Asqd + Bsqd

    elif space_group_number == 148:
        # R-3
        # Using Rhombohedral coordinates
        hxkylz = 2 * pi * torch.einsum("ji,klj->kil", hkl, asymmetric_frac_coords)
        kxlyhz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 1])
                + torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 2])
            )
        )
        lxhykz = (
            2
            * pi
            * (
                torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:, :, 0])
                + torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:, :, 1])
                + torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:, :, 2])
            )
        )

        chx = torch.cos(hxkylz)
        ckx = torch.cos(kxlyhz)
        clx = torch.cos(lxhykz)

        A = 2 * (chx + ckx + clx)

        # Using hexagonal coordinates, the equivalent equations would be as below
        # i = -1*(hkl[0] + hkl[1])
        # chkl   = torch.cos(2 * pi * (hkl[1] + hkl[2] - hkl[0]).view(1,peaks,1)/3)
        # hxkylz = 2 * pi * torch.einsum("ji,klj->kil", hkl, asymmetric_frac_coords)
        # kxiyhz = 2 * pi * (torch.einsum("i,jk->jik", hkl[1], asymmetric_frac_coords[:,:,0])
        #                    + torch.einsum("i,jk->jik", i, asymmetric_frac_coords[:,:,1])
        #                    + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:,:,2]))
        # ixhylz = 2 * pi * (torch.einsum("i,jk->jik", i, asymmetric_frac_coords[:,:,0])
        #                    + torch.einsum("i,jk->jik", hkl[0], asymmetric_frac_coords[:,:,1])
        #                    + torch.einsum("i,jk->jik", hkl[2], asymmetric_frac_coords[:,:,2]))
        # chx = torch.cos(hxkylz)
        # ckx = torch.cos(kxiyhz)
        # cix = torch.cos(ixhylz)#
        # A = 2 * (1 + 2*chkl) * chx * ckx * cix

        intensities = (
            torch.einsum("ij,bij->bij", intensity_calc_prefix_fs_asymmetric, A).sum(
                dim=2
            )
            ** 2
        )

    else:
        # Use a fall-back method to generate all equivalent positions in the unit cell
        intensities = _intensities_from_symmetry_expansion(
            asymmetric_frac_coords,
            hkl,
            intensity_calc_prefix_fs,
            nsamples_ones,
            affine_matrices,
            centrosymmetric,
        )

    return intensities


def apply_MD_PO_correction(
    calculated_intensities: Tensor,
    cosP: Tensor,
    sinP: Tensor,
    factor: Tensor,
    eps: float = 1e-12,
) -> Tensor:
    """
    An implementation of March-Dollase preferred orientation correction, adapted
    from the GSAS-II source code.

    Original code can be found in:
    GSASIIstrMath.py > GetPrefOri

    For original source code, see here:
        https://subversion.xray.aps.anl.gov/pyGSAS/trunk/GSASIIstrMath.py

    Args:
        calculated_intensities (Tensor): Calculated intensities
        cosP (Tensor): cosP, calculated in advance - see chisqd_inputs.py
        sinP (Tensor): sinP, calculated in advance - see chisqd_inputs.py
        factor (Tensor): The (sqrt of the) March-Dollase factor. Sqrt used to
            avoid negative numbers.
        eps (float): A small number to prevent numerical errors when using loss
            functions such as X*log(X). Defaults to 1e-12

    Returns:
        Tensor: Modified intensities, with PO correction applied
    """
    A_all = (
        1.0
        / torch.sqrt(
            (((factor + eps) ** 2) * cosP) ** 2 + sinP**2 / ((factor + eps) ** 2)
        )
    ) ** 3
    return calculated_intensities * A_all


# ---------------------------------------------------------------------------
# Fused intensity calculation with torch.compile.
#
# The eager implementation materialises a
# (n_samples, n_reflections, n_atoms) tensor and touches it several times, so
# it already runs near the memory roofline. Inductor fuses away the
# intermediate (and the backward pass), making it the preferred compiled path
# for the space groups with dedicated equations. Compilation is controlled by
# the explicit allow_compile and compile_mode arguments resolved from Settings.
# ---------------------------------------------------------------------------

# Single source for the space groups with dedicated structure-factor branches.
# The branch chain in _calculate_intensities_body must match this set; the
# compile tier and selector consume this same set rather than keeping a copy.
DEDICATED_SPACE_GROUPS = frozenset(
    {1, 2, 3, 4, 5, 7, 9, 11, 12, 13, 14, 15, 18, 19, 29, 33, 60, 61, 62, 88, 92, 148}
)
_COMPILED_SGS = DEDICATED_SPACE_GROUPS
_COMPILE_MODES = frozenset({"default", "reduce-overhead"})

_compiled_calculate_intensities = None
_compile_warmed = False
_compile_disabled = False
_triton_unavailable_announced = False
_fused_disabled = False


def calculate_intensities(
    inputs: chisqd_inputs.ChisqdInputs,
    asymmetric_frac_coords: Tensor,
    *,
    coords_sample_major: bool = True,
    backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
) -> Tensor:
    """Calculate PXRD intensities for a typed input bundle and coordinates.

    Dispatches to the fused Triton kernel when the capability predicate holds,
    then the torch.compile'd implementation for space groups with a dedicated
    structure-factor equation, and finally the eager PyTorch reference body.
    An explicit backend requests one tier: an incapable explicit request raises
    BackendUnavailableError naming the unmet condition, while automatic
    selection falls back to the next tier.

    Args:
        inputs: Frozen chisqd input bundle carrying reflections, prefixes,
            affine matrices, symmetry flags and the space-group number.
        asymmetric_frac_coords: Atomic fractional coordinates in either the
            sample-major (n_samples, n_atoms, 3) layout or, when
            ``coords_sample_major`` is False, the atom-major
            (n_atoms, 3, n_samples) layout.
        coords_sample_major: Declares which coordinate layout is supplied.
            Non-sample-major coordinates are consumed directly only by the
            fused Triton path; lower tiers receive a contiguous permuted copy.
        backend: Explicit backend name or ``None``/"auto" for automatic
            selection.
        allow_compile: Whether the compile tier may be used.
        compile_mode: ``torch.compile`` mode for the compile tier.

    Returns:
        Tensor of calculated intensities with shape
        ``(n_samples, n_reflections)``.

    Raises:
        ValueError: If ``compile_mode`` is not recognised.
        backends.BackendUnavailableError: If an explicitly requested backend
            cannot handle the input.
    """
    global _compiled_calculate_intensities
    global _compile_warmed, _compile_disabled
    global _triton_unavailable_announced, _fused_disabled

    hkl = inputs.hkl
    intensity_calc_prefix_fs = inputs.prefix_full
    intensity_calc_prefix_fs_asymmetric = inputs.prefix_asym
    nsamples_ones = inputs.nsamples_ones
    affine_matrices = inputs.affine
    centrosymmetric = inputs.centrosymmetric
    space_group_number = inputs.space_group_number
    use_dedicated_branch = inputs.use_dedicated_branch

    if compile_mode not in _COMPILE_MODES:
        allowed = ", ".join(sorted(_COMPILE_MODES))
        raise ValueError(
            f"unsupported compile_mode {compile_mode!r}; choose one of: {allowed}"
        )
    requested_backend = backends.parse_backend(backend)
    fused_reason = backends.intensities_unavailable_reason(
        asymmetric_frac_coords,
        hkl,
        intensity_calc_prefix_fs,
        affine_matrices,
        coords_sample_major=coords_sample_major,
    )
    compile_reason = (
        backends.compile_unavailable_reason(
            space_group_number, _COMPILED_SGS, allow_compile=allow_compile
        )
        if use_dedicated_branch
        else "non-standard space-group setting has no dedicated branch to compile"
    )
    if requested_backend is None and _fused_disabled:
        fused_reason = fused_reason or "fused kernels disabled after an earlier failure"
    resolved = backends.resolve_intensity_backend(
        backend,
        fused_reason,
        compile_reason,
        compile_available=not _compile_disabled,
    )
    want_triton = resolved is backends.Backend.FUSED
    want_compile = resolved is backends.Backend.COMPILE

    # Fused Triton intensity kernels cover every space group via the generic
    # symmetry-expansion fallback with cosine/sine coset halving. These
    # avoid materialising the (n_samples, n_refl, n_atoms) tensor at all, which
    # is what limits the compiled backward in particular.
    if want_triton:
        try:
            from gallop.core.backends import intensities_triton as _ti
        except Exception as _exc:
            if requested_backend is backends.Backend.FUSED:
                raise backends.BackendUnavailableError(
                    f"fused intensity backend unavailable: {_exc}"
                ) from _exc
            _fused_disabled = True
            if not _triton_unavailable_announced:
                _triton_unavailable_announced = True
                logger.warning(
                    "fused intensity kernels unavailable (%s); using the next tier",
                    _exc,
                )
            _ti = None
            want_triton = False
        if _ti is not None:
            try:
                return _ti.calculate_intensities(
                    asymmetric_frac_coords,
                    hkl,
                    intensity_calc_prefix_fs,
                    intensity_calc_prefix_fs_asymmetric,
                    nsamples_ones,
                    affine_matrices,
                    centrosymmetric,
                    space_group_number,
                    coords_sample_major=coords_sample_major,
                )
            except _ti.Unsupported as _exc:
                if requested_backend is backends.Backend.FUSED:
                    raise backends.BackendUnavailableError(
                        f"fused intensity backend unavailable: {_exc}"
                    ) from _exc
                want_triton = False
            except Exception as _exc:
                if requested_backend is backends.Backend.FUSED:
                    raise
                _fused_disabled = True
                want_triton = False
                if not _triton_unavailable_announced:
                    _triton_unavailable_announced = True
                    logger.warning(
                        "fused intensity kernels failed (%s: %s); "
                        "using the next tier for the rest of this process",
                        type(_exc).__name__,
                        _exc,
                    )

    if (
        resolved is backends.Backend.FUSED
        and requested_backend is None
        and not want_triton
    ):
        want_compile = compile_reason is None and not _compile_disabled

    if coords_sample_major:
        coords = asymmetric_frac_coords
    else:
        # the compiled/eager implementations expect (n_samples, n_atoms, 3)
        coords = asymmetric_frac_coords.permute(2, 0, 1).contiguous()

    if want_compile and not _compile_disabled:
        if _compiled_calculate_intensities is None:
            _compiled_calculate_intensities = torch.compile(
                _calculate_intensities_body, mode=compile_mode, dynamic=False
            )
        body_args = (
            coords,
            hkl,
            intensity_calc_prefix_fs,
            intensity_calc_prefix_fs_asymmetric,
            nsamples_ones,
            affine_matrices,
            centrosymmetric,
            space_group_number,
            use_dedicated_branch,
        )
        if _compile_warmed:
            return _compiled_calculate_intensities(*body_args)
        # First call: trace it. If Dynamo cannot handle it, disable compilation
        # for the rest of the process rather than failing a live run.
        try:
            out = _compiled_calculate_intensities(*body_args)
        except Exception as exc:
            _compile_disabled = True
            logger.warning(
                "torch.compile for intensities failed to trace (%s: %s); "
                "using the eager reference implementation",
                type(exc).__name__,
                str(exc)[:200],
            )
        else:
            _compile_warmed = True
            logger.info(
                "using torch.compile for the intensity calculation (SG %s, mode %s)",
                space_group_number,
                compile_mode,
            )
            return out

    return _calculate_intensities_body(
        coords,
        hkl,
        intensity_calc_prefix_fs,
        intensity_calc_prefix_fs_asymmetric,
        nsamples_ones,
        affine_matrices,
        centrosymmetric,
        space_group_number,
        use_dedicated_branch,
    )


def compiled_space_groups() -> frozenset[int]:
    """Return the space groups that currently have dedicated reference branches."""
    return _COMPILED_SGS


def compilation_disabled() -> bool:
    """Return whether the compile intensity tier has been disabled for this process."""
    return bool(_compile_disabled)
