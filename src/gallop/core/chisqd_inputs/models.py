"""Typed records for the chisqd input pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from torch import Tensor


class Layout(StrEnum):
    """Declared memory layout for atomic coordinate tensors."""

    SAMPLE_MAJOR = "sample_major"
    ATOM_MAJOR = "atom_major"


@dataclass(frozen=True, slots=True)
class ZmTensors:
    """Index blocks and reference tensors describing the Z-matrix fragments."""

    position: tuple[Tensor, ...]
    rotation: tuple[Tensor, ...]
    torsion: tuple[Tensor, ...]
    initial_D2: tuple[Tensor, ...]
    zmatrices_degrees_of_freedom: tuple[int, ...]
    bond_connection: tuple[Tensor, ...]
    angle_connection: tuple[Tensor, ...]
    torsion_connection: tuple[Tensor, ...]
    torsion_refinable_indices: tuple[Tensor, ...]
    init_cart_coords: tuple[Tensor | None, ...]


@dataclass(frozen=True, slots=True)
class ReflectionTensors:
    """Reflection, symmetry and chi-squared tensors derived from PXRD data."""

    hkl: Tensor
    affine: Tensor
    lattice_inv: Tensor
    observed: Tensor
    inv_cov: Tensor
    chisqd_scale_sum_1_1: Tensor


@dataclass(frozen=True, slots=True)
class ChisqdInputs:
    """Frozen typed inputs for the geometry, intensity and chi-squared pipeline.

    Args:
        external: External degrees of freedom, shape ``(n_samples, n_ext)``.
            ``None`` for the direct-from-CIF path.
        internal: Internal torsion degrees of freedom, shape
            ``(n_samples, n_int)``. ``None`` for the direct-from-CIF path.
        hkl: Reflection indices as a contiguous tensor of shape
            ``(3, n_reflections)`` on the working device/dtype.
        prefix_full: Full-cell atomic scattering prefix of shape
            ``(n_reflections, n_cell_atoms)``.
        affine: Space-group affine matrices of shape ``(n_ops, 4, 4)``.
        lattice_inv: Inverse lattice matrix of shape ``(3, 3)``.
        observed: Observed intensities of shape ``(n_reflections,)``.
        inv_cov: Inverse covariance matrix of shape
            ``(n_reflections, n_reflections)``.
        chisqd_scale_sum_1_1: Cached ``inv_cov @ observed`` vector of shape
            ``(n_reflections,)``.
        centrosymmetric: Whether the resolved space group has an
            origin-centered inversion (inversion translation integral modulo
            the unit cell), so the full-cell sine structure-factor sum vanishes
            identically.  Crystallographic centrosymmetry alone is not enough:
            origin-choice settings with a fractional inversion translation must
            pass ``False`` so both cosine and sine terms are evaluated.
        position: Per-fragment position index tensors into ``external``.
        rotation: Per-fragment quaternion index tensors into ``external``.
        torsion: Per-fragment torsion index tensors into ``internal``.
        initial_D2: Per-fragment Natural Extension Reference Frame (NeRF)
            reference matrices (the per-atom local-frame displacement vectors).
        zmatrices_degrees_of_freedom: Degree-of-freedom count per fragment.
        bond_connection: Per-fragment NeRF bond index tensors.
        angle_connection: Per-fragment NeRF angle index tensors.
        torsion_connection: Per-fragment NeRF torsion index tensors.
        torsion_refinable_indices: Per-fragment refinable torsion indices.
        init_cart_coords: Per-fragment initial Cartesian coordinates for rigid
            fragments, or ``None`` for non-rigid fragments.
        asymmetric_frac_coords: Direct asymmetric-unit fractional coordinates
            for the CIF path, or ``None`` for the Z-matrix path.
        layout: Declared coordinate layout for downstream consumers.
    """

    external: Tensor | None
    internal: Tensor | None
    hkl: Tensor
    prefix_full: Tensor
    affine: Tensor
    lattice_inv: Tensor
    observed: Tensor
    inv_cov: Tensor
    chisqd_scale_sum_1_1: Tensor
    centrosymmetric: bool
    position: tuple[Tensor, ...]
    rotation: tuple[Tensor, ...]
    torsion: tuple[Tensor, ...]
    initial_D2: tuple[Tensor, ...]
    zmatrices_degrees_of_freedom: tuple[int, ...]
    bond_connection: tuple[Tensor, ...]
    angle_connection: tuple[Tensor, ...]
    torsion_connection: tuple[Tensor, ...]
    torsion_refinable_indices: tuple[Tensor, ...]
    init_cart_coords: tuple[Tensor | None, ...]
    asymmetric_frac_coords: Tensor | None = None
    layout: Layout = Layout.SAMPLE_MAJOR

    @property
    def from_cif(self) -> bool:
        """Return whether this input container represents the direct-from-CIF path."""
        return self.asymmetric_frac_coords is not None

    @property
    def n_reflections(self) -> int:
        """Return the number of reflections represented by the input container."""
        return int(self.hkl.shape[1])

    @property
    def n_samples(self) -> int:
        """Return the batch size represented by the input container."""
        if self.external is not None:
            return int(self.external.shape[0])
        if self.asymmetric_frac_coords is not None:
            return int(self.asymmetric_frac_coords.shape[0])
        raise ValueError(
            "chisqd inputs must carry external or asymmetric fractional coordinates"
        )
