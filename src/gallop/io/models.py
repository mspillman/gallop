"""Validated data records exchanged at the input/output boundary."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Self, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
from pymatgen.core.lattice import Lattice

from gallop.core.space_group import (
    ResolvedSpaceGroup,
    resolve_space_group,
    same_symmetry_operations,
    space_group_from_cif_metadata,
    validate_space_group_operations,
)


class DataSource(StrEnum):
    """Input program or file format that produced a PXRD data record."""

    DASH = "dash"
    GSAS = "gsas"
    TOPAS = "topas"
    SHELX = "shelx"


class PxrdData(BaseModel):
    """Validated Pawley or single-crystal data loaded from an input file."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    hkl: NDArray[np.int64] = Field(
        ...,
        description="Reflection Miller indices with shape (n_refl, 3).",
    )
    intensities: NDArray[np.float64] = Field(
        ...,
        description="Observed integrated intensities with shape (n_refl,).",
    )
    inverse_covariance_matrix: NDArray[np.float64] = Field(
        ...,
        description="Symmetric positive-definite inverse covariance (n_refl, n_refl).",
    )
    lattice: Lattice
    space_group: ResolvedSpaceGroup
    sg_number: int
    source: DataSource
    wavelength: float | None = None
    twotheta: NDArray[np.float64] | None = Field(
        default=None,
        description="Two-theta values in degrees, shape (n_refl,) or (n_points,).",
    )
    dspacing: NDArray[np.float64] | None = Field(
        default=None,
        description="d-spacings in Angstroms, shape (n_refl,).",
    )
    sigma: NDArray[np.float64] | None = None
    profile: NDArray[np.float64] | None = Field(
        default=None,
        description=(
            "DASH profile/observed pattern with shape (n_points, 3): "
            "column 0 is 2-theta, column 1 observed intensity, column 2 positive ESD."
        ),
    )
    baseline_peaks: NDArray[np.float64] | None = Field(
        default=None,
        description="Calculated peak profiles with shape (n_refl, n_points).",
    )
    n_contributing_peaks: NDArray[np.float64] | None = Field(
        default=None,
        description="Per-profile-point contributing peak counts, shape (n_points,).",
    )
    pawley_chi_sq: float | None = None
    sg_setting: str | None = None
    sg_dash_number: int | None = None
    sg_hermann_mauguin: str | None = None
    original_sg_number: int | None = None
    unit_cell: NDArray[np.float64] | None = None
    single_crystal: bool = False

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: Any) -> DataSource:
        """Require an explicit DataSource value rather than coercing arbitrary labels."""
        if not isinstance(value, DataSource):
            raise ValueError("source must be a DataSource value")
        return value

    @field_validator("hkl", mode="before")
    @classmethod
    def _validate_hkl(cls, value: Any) -> NDArray[np.int64]:
        """Validate hkl shape and integer dtype before storing int64 reflections."""
        if not isinstance(value, np.ndarray):
            raise ValueError("hkl must be a numpy array")
        if value.ndim != 2 or value.shape[1] != 3:
            raise ValueError("hkl must have shape (n_refl, 3)")
        if not np.issubdtype(value.dtype, np.integer):
            raise ValueError("hkl must have an integer dtype")
        return np.asarray(value, dtype=np.int64)

    @field_validator("intensities", "inverse_covariance_matrix", mode="before")
    @classmethod
    def _validate_required_float_array(
        cls, value: Any, info: Any
    ) -> NDArray[np.float64]:
        """Require required numeric arrays to be floating numpy arrays."""
        name = info.field_name
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{name} must be a numpy array")
        if not np.issubdtype(value.dtype, np.floating):
            raise ValueError(f"{name} must have a floating dtype")
        return value

    @field_validator(
        "twotheta",
        "dspacing",
        "sigma",
        "profile",
        "baseline_peaks",
        "n_contributing_peaks",
        "unit_cell",
        mode="before",
    )
    @classmethod
    def _validate_optional_float_array(
        cls, value: Any, info: Any
    ) -> NDArray[np.float64] | None:
        """Require optional numeric arrays to be floating numpy arrays or None."""
        if value is None:
            return None
        name = info.field_name
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{name} must be a numpy array")
        if not np.issubdtype(value.dtype, np.floating):
            raise ValueError(f"{name} must have a floating dtype")
        return value

    @model_validator(mode="after")
    def _validate_consistency(self) -> Self:
        """Validate shapes, finite values, covariance symmetry, cell and symmetry domains."""
        if not isinstance(self.lattice, Lattice):
            raise ValueError("lattice must be a Lattice instance")
        if not isinstance(self.space_group, ResolvedSpaceGroup):
            raise ValueError("space_group must be a ResolvedSpaceGroup instance")
        n_refl = int(self.hkl.shape[0])
        if self.intensities.shape != (n_refl,):
            raise ValueError("intensities length must match hkl row count")
        if self.inverse_covariance_matrix.shape != (n_refl, n_refl):
            raise ValueError("inverse_covariance_matrix must be (n_refl, n_refl)")
        if not np.all(np.isfinite(self.intensities)):
            raise ValueError("intensities must contain finite values")
        if not np.all(np.isfinite(self.inverse_covariance_matrix)):
            raise ValueError("inverse_covariance_matrix must contain finite values")
        if not np.allclose(
            self.inverse_covariance_matrix,
            self.inverse_covariance_matrix.T,
            rtol=1e-10,
            atol=1e-10,
        ):
            raise ValueError("inverse_covariance_matrix must be symmetric")
        if np.any(np.diag(self.inverse_covariance_matrix) <= 0.0):
            raise ValueError("inverse_covariance_matrix diagonal must be positive")
        if (self.twotheta is None) == (self.dspacing is None):
            raise ValueError("exactly one of twotheta or dspacing must be supplied")
        for name, array in (
            ("twotheta", self.twotheta),
            ("dspacing", self.dspacing),
            ("sigma", self.sigma),
        ):
            if array is None:
                continue
            if array.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            if array.shape[0] != n_refl:
                raise ValueError(f"{name} length must be {n_refl}")
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must contain finite values")
        n_points: int | None = None
        if self.profile is not None:
            if self.profile.ndim != 2 or self.profile.shape[1] != 3:
                raise ValueError("profile must have shape (n_points, 3)")
            n_points = int(self.profile.shape[0])
            if not np.all(np.isfinite(self.profile)):
                raise ValueError("profile must contain finite values")
            if np.any(self.profile[:, 2] <= 0.0):
                raise ValueError("profile esd column must be positive")
        if self.baseline_peaks is not None:
            if self.profile is None:
                raise ValueError("baseline_peaks requires profile data")
            if self.baseline_peaks.shape != (n_refl, n_points):
                raise ValueError("baseline_peaks must have shape (n_refl, n_points)")
            if not np.all(np.isfinite(self.baseline_peaks)):
                raise ValueError("baseline_peaks must contain finite values")
        if self.n_contributing_peaks is not None:
            if self.profile is None:
                raise ValueError("n_contributing_peaks requires profile data")
            if self.n_contributing_peaks.ndim != 1:
                raise ValueError("n_contributing_peaks must be one-dimensional")
            if self.n_contributing_peaks.shape[0] != n_points:
                raise ValueError(f"n_contributing_peaks length must be {n_points}")
            if not np.all(np.isfinite(self.n_contributing_peaks)):
                raise ValueError("n_contributing_peaks must contain finite values")
        if self.unit_cell is not None:
            if self.unit_cell.shape != (6,):
                raise ValueError("unit_cell must have shape (6,)")
            if not np.all(np.isfinite(self.unit_cell)):
                raise ValueError("unit_cell must contain finite values")
            if np.any(self.unit_cell[:3] <= 0.0):
                raise ValueError("unit_cell lengths must be positive")
            if np.any((self.unit_cell[3:] <= 0.0) | (self.unit_cell[3:] >= 180.0)):
                raise ValueError("unit_cell angles must lie between 0 and 180 degrees")
        if self.sg_number <= 0:
            raise ValueError("sg_number must be positive")
        if self.space_group.int_number != self.sg_number:
            raise ValueError(
                "sg_number must match the space group international number"
            )
        if self.sg_setting is not None:
            resolved_setting = resolve_space_group(
                it_number=self.sg_number, setting=self.sg_setting
            )
            if not same_symmetry_operations(
                resolved_setting.symmetry_ops, self.space_group.symmetry_ops
            ):
                raise ValueError(
                    "sg_setting is inconsistent with the resolved space group"
                )
        if self.sg_dash_number is not None and self.sg_dash_number <= 0:
            raise ValueError("sg_dash_number must be positive")
        if self.sg_hermann_mauguin is not None and not self.sg_hermann_mauguin.strip():
            raise ValueError("sg_hermann_mauguin must not be empty")
        validate_space_group_operations(
            self.space_group.symmetry_ops, lattice=self.lattice
        )
        if self.wavelength is not None:
            if not np.isfinite(self.wavelength) or self.wavelength <= 0.0:
                raise ValueError("wavelength must be finite and positive")
        if self.pawley_chi_sq is not None and not np.isfinite(self.pawley_chi_sq):
            raise ValueError("pawley_chi_sq must be finite")
        if self.original_sg_number is not None and self.original_sg_number <= 0:
            raise ValueError("original_sg_number must be positive")
        return self

    @field_serializer(
        "hkl",
        "intensities",
        "inverse_covariance_matrix",
        "twotheta",
        "dspacing",
        "sigma",
        "profile",
        "baseline_peaks",
        "n_contributing_peaks",
        "unit_cell",
        when_used="json",
    )
    def _serialize_array(self, value: NDArray[Any] | None) -> list[Any] | None:
        """Serialise numpy array fields to nested lists for JSON output."""
        return None if value is None else value.tolist()

    @field_serializer("lattice", when_used="json")
    def _serialize_lattice(self, value: Lattice) -> dict[str, Any]:
        """Serialise the pymatgen lattice to its dictionary representation."""
        return value.as_dict()

    @field_serializer("space_group", when_used="json")
    def _serialize_space_group(self, value: ResolvedSpaceGroup) -> dict[str, Any]:
        """Serialise the resolved space group together with its setting metadata."""
        return value.as_dict()


class ZMatrixData(BaseModel):
    """Validated internal coordinates and connectivity read from a Z-matrix file."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    elements: tuple[str, ...]
    coords: NDArray[np.float64]
    bond_connection: NDArray[np.int64]
    angle_connection: NDArray[np.int64]
    torsion_connection: NDArray[np.int64]
    bond_refinable: NDArray[np.int64]
    angle_refinable: NDArray[np.int64]
    torsion_refinable: NDArray[np.int64]
    occus: NDArray[np.float64]
    atom_names: tuple[str, ...]
    dw_factors: dict[str, float] = Field(default_factory=dict)

    @field_validator("coords", mode="before")
    @classmethod
    def _validate_coords(cls, value: Any) -> NDArray[np.float64]:
        """Require a two-dimensional floating coordinate array."""
        if not isinstance(value, np.ndarray):
            raise ValueError("coords must be a numpy array")
        if value.ndim != 2 or value.shape[1] != 3:
            raise ValueError("coords must have shape (n_atoms, 3)")
        if not np.issubdtype(value.dtype, np.floating):
            raise ValueError("coords must have a floating dtype")
        return value

    @field_validator(
        "bond_connection",
        "angle_connection",
        "torsion_connection",
        "bond_refinable",
        "angle_refinable",
        "torsion_refinable",
        mode="before",
    )
    @classmethod
    def _validate_integer_vector(cls, value: Any, info: Any) -> NDArray[np.int64]:
        """Require one-dimensional integer connectivity and refinement arrays."""
        name = info.field_name
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{name} must be a numpy array")
        if value.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f"{name} must have an integer dtype")
        return np.asarray(value, dtype=np.int64)

    @field_validator("occus", mode="before")
    @classmethod
    def _validate_occus(cls, value: Any) -> NDArray[np.float64]:
        """Require a one-dimensional floating occupancy array."""
        if not isinstance(value, np.ndarray):
            raise ValueError("occus must be a numpy array")
        if value.ndim != 1:
            raise ValueError("occus must be one-dimensional")
        if not np.issubdtype(value.dtype, np.floating):
            raise ValueError("occus must have a floating dtype")
        return value

    @model_validator(mode="after")
    def _validate_lengths(self) -> Self:
        """Validate atom counts, finite coordinates and finite occupancies."""
        n_atoms = len(self.elements)
        if n_atoms == 0:
            raise ValueError("Z-matrix must contain at least one atom")
        if len(self.atom_names) != n_atoms:
            raise ValueError("atom_names length must match the element count")
        for name, array in (
            ("coords", self.coords),
            ("bond_connection", self.bond_connection),
            ("angle_connection", self.angle_connection),
            ("torsion_connection", self.torsion_connection),
            ("bond_refinable", self.bond_refinable),
            ("angle_refinable", self.angle_refinable),
            ("torsion_refinable", self.torsion_refinable),
            ("occus", self.occus),
        ):
            if array.shape[0] != n_atoms:
                raise ValueError(f"{name} length must be {n_atoms}")
        if not np.all(np.isfinite(self.coords)):
            raise ValueError("coords must contain finite values")
        if not np.all(np.isfinite(self.occus)):
            raise ValueError("occus must contain finite values")
        if any(not np.isfinite(value) for value in self.dw_factors.values()):
            raise ValueError("dw_factors must contain finite values")
        return self

    @field_serializer(
        "coords",
        "bond_connection",
        "angle_connection",
        "torsion_connection",
        "bond_refinable",
        "angle_refinable",
        "torsion_refinable",
        "occus",
        when_used="json",
    )
    def _serialize_array(self, value: NDArray[Any]) -> list[Any]:
        """Serialise numpy array fields to nested lists for JSON output."""
        return cast(list[Any], value.tolist())


class CifAtomSite(BaseModel):
    """One atom site parsed from a CIF loop with optional ESDs and displacement data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str | None = None
    type_symbol: str
    fract_x: float
    fract_y: float
    fract_z: float
    fract_x_esd: float | None = None
    fract_y_esd: float | None = None
    fract_z_esd: float | None = None
    occupancy: float = 1.0
    occupancy_esd: float | None = None
    b_iso: float | None = None
    b_iso_esd: float | None = None
    u_iso: float | None = None
    u_iso_esd: float | None = None

    @field_validator("type_symbol")
    @classmethod
    def _validate_type_symbol(cls, value: str) -> str:
        """Require a non-empty atom type symbol."""
        if not value.strip():
            raise ValueError("atom type_symbol must not be empty")
        return value.strip()


class CifData(BaseModel):
    """Validated crystallographic metadata and atom sites parsed from a CIF block."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    block_name: str
    cell: tuple[float, float, float, float, float, float]
    cell_esds: tuple[float | None, ...] = (None, None, None, None, None, None)
    space_group_name: str | None = None
    space_group_number: int | None = None
    space_group_hall_symbol: str | None = None
    space_group_setting: str | None = None
    symmetry_operations: tuple[str, ...] = ()
    atom_sites: tuple[CifAtomSite, ...] = ()
    wavelength: float | None = None
    temperature: float | None = None

    @model_validator(mode="after")
    def _validate_domains(self) -> Self:
        """Validate cell domains, space-group number range and symmetry-operation presence."""
        if any(not np.isfinite(value) for value in self.cell):
            raise ValueError("cell parameters must be finite")
        if any(value <= 0.0 for value in self.cell[:3]):
            raise ValueError("cell lengths must be positive")
        if any(value <= 0.0 or value >= 180.0 for value in self.cell[3:]):
            raise ValueError("cell angles must lie between 0 and 180 degrees")
        if len(self.cell_esds) != 6:
            raise ValueError("cell_esds must contain six entries")
        for esd in self.cell_esds:
            if esd is not None and (not np.isfinite(esd) or esd < 0.0):
                raise ValueError("cell_esds must be finite and non-negative")
        if self.space_group_number is not None and not (
            1 <= self.space_group_number <= 230
        ):
            raise ValueError("space_group_number must be between 1 and 230")
        if self.space_group_hall_symbol is not None and not (
            self.space_group_hall_symbol.strip()
        ):
            raise ValueError("space_group_hall_symbol must not be empty")
        if (
            self.space_group_setting is not None
            and not self.space_group_setting.strip()
        ):
            raise ValueError("space_group_setting must not be empty")
        if self.wavelength is not None and (
            not np.isfinite(self.wavelength) or self.wavelength <= 0.0
        ):
            raise ValueError("wavelength must be finite and positive")
        if self.temperature is not None and not np.isfinite(self.temperature):
            raise ValueError("temperature must be finite")
        for site in self.atom_sites:
            coordinates = (site.fract_x, site.fract_y, site.fract_z)
            if any(not np.isfinite(value) for value in coordinates):
                raise ValueError("atom-site coordinates must be finite")
            if not np.isfinite(site.occupancy) or not 0.0 <= site.occupancy <= 1.0:
                raise ValueError("atom-site occupancy must lie between 0 and 1")
            for displacement in (site.b_iso, site.u_iso):
                if displacement is not None and not np.isfinite(displacement):
                    raise ValueError("atom-site displacement parameters must be finite")
            for esd in (
                site.fract_x_esd,
                site.fract_y_esd,
                site.fract_z_esd,
                site.occupancy_esd,
                site.b_iso_esd,
                site.u_iso_esd,
            ):
                if esd is not None and (not np.isfinite(esd) or esd < 0.0):
                    raise ValueError("atom-site ESDs must be finite and non-negative")
        if (
            self.space_group_number is not None
            or self.space_group_name is not None
            or self.space_group_hall_symbol is not None
            or self.space_group_setting is not None
            or self.symmetry_operations
        ):
            lattice = Lattice.from_parameters(*self.cell)
            space_group_from_cif_metadata(
                it_number=self.space_group_number,
                hermann_mauguin=self.space_group_name,
                hall_symbol=self.space_group_hall_symbol,
                setting=self.space_group_setting,
                symmetry_operations=self.symmetry_operations,
                lattice=lattice,
            )
        return self
