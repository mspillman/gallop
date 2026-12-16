"""Validated data structures returned by input-format parsers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from pymatgen.core import Lattice
from pymatgen.symmetry.groups import SpaceGroup


class DataSource(StrEnum):
    """Input program or file format that produced a CrystalData record."""

    DASH = "dash"
    GSAS = "gsas"
    TOPAS = "topas"
    SHELX = "shelx"


@dataclass(frozen=True, slots=True)
class CrystalData:
    """Validated Pawley or single-crystal data loaded from an input file."""

    hkl: NDArray[np.int64]
    intensities: NDArray[np.float64]
    inverse_covariance_matrix: NDArray[np.float64]
    lattice: Lattice
    space_group: SpaceGroup
    sg_number: int
    source: DataSource
    wavelength: float | None = None
    twotheta: NDArray[np.float64] | None = None
    dspacing: NDArray[np.float64] | None = None
    sigma: NDArray[np.float64] | None = None
    profile: NDArray[np.float64] | None = None
    baseline_peaks: NDArray[np.float64] | None = None
    n_contributing_peaks: NDArray[np.float64] | None = None
    pawley_chi_sq: float | None = None
    sg_setting: str | None = None
    original_sg_number: int | None = None
    unit_cell: NDArray[np.float64] | None = None
    single_crystal: bool = False

    def __post_init__(self) -> None:
        """Validate shapes, dtypes and mutually exclusive profile-basis fields."""
        if not isinstance(self.source, DataSource):
            raise ValueError("source must be a DataSource value")
        if self.hkl.ndim != 2 or self.hkl.shape[1] != 3:
            raise ValueError("hkl must have shape (n_refl, 3)")
        if not np.issubdtype(self.hkl.dtype, np.integer):
            raise ValueError("hkl must have an integer dtype")
        n_refl = int(self.hkl.shape[0])
        if self.intensities.shape != (n_refl,):
            raise ValueError("intensities length must match hkl row count")
        if not np.issubdtype(self.intensities.dtype, np.floating):
            raise ValueError("intensities must have a floating dtype")
        if self.inverse_covariance_matrix.shape != (n_refl, n_refl):
            raise ValueError("inverse_covariance_matrix must be (n_refl, n_refl)")
        if not np.issubdtype(self.inverse_covariance_matrix.dtype, np.floating):
            raise ValueError("inverse_covariance_matrix must have a floating dtype")
        if not np.allclose(
            self.inverse_covariance_matrix,
            self.inverse_covariance_matrix.T,
            rtol=1e-10,
            atol=1e-10,
        ):
            raise ValueError("inverse_covariance_matrix must be symmetric")
        if (self.twotheta is None) == (self.dspacing is None):
            raise ValueError("exactly one of twotheta or dspacing must be supplied")
        if self.twotheta is not None:
            self._validate_vector("twotheta", self.twotheta, n_refl)
        if self.dspacing is not None:
            self._validate_vector("dspacing", self.dspacing, n_refl)
        if self.sigma is not None:
            self._validate_vector("sigma", self.sigma, n_refl)
        if self.unit_cell is not None and self.unit_cell.shape != (6,):
            raise ValueError("unit_cell must have shape (6,)")
        n_points: int | None = None
        if self.profile is not None:
            if self.profile.ndim != 2 or self.profile.shape[1] != 3:
                raise ValueError("profile must have shape (n_points, 3)")
            n_points = int(self.profile.shape[0])
        if self.baseline_peaks is not None:
            if self.baseline_peaks.shape != (n_refl, n_points):
                raise ValueError("baseline_peaks must have shape (n_refl, n_points)")
        if self.n_contributing_peaks is not None:
            self._validate_vector(
                "n_contributing_peaks", self.n_contributing_peaks, n_points
            )
        if self.sg_number <= 0:
            raise ValueError("sg_number must be positive")

    @staticmethod
    def _validate_vector(
        name: str, array: NDArray[np.float64], length: int | None
    ) -> None:
        """Validate a one-dimensional floating vector against its expected length."""
        if array.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if length is not None and array.shape[0] != length:
            raise ValueError(f"{name} length must be {length}")
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"{name} must have a floating dtype")
