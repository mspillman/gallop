"""SHELX single-crystal ins/hkl/cif parser.

SHELX intensities are assumed to use the HKLF 4 format.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pymatgen.core import Lattice
from pymatgen.symmetry.groups import SpaceGroup

from gallop.io.cif import read_cif_data
from gallop.io.models import DataSource, PxrdData


def _parse_float(token: str, *, filename: str, line_no: int, field: str) -> float:
    """Parse one finite floating-point token with file and line context."""
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(
            f"{filename}:{line_no}: invalid {field} value {token!r}"
        ) from exc
    if not np.isfinite(value):
        raise ValueError(f"{filename}:{line_no}: non-finite {field} value {token!r}")
    return value


def _parse_int(token: str, *, filename: str, line_no: int, field: str) -> int:
    """Parse one integer token with file and line context."""
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(
            f"{filename}:{line_no}: invalid {field} value {token!r}"
        ) from exc


def get_data_from_ins(filename: str) -> tuple[str, np.ndarray, float | None]:
    """Read space group, cell array and wavelength from a SHELX .ins file."""
    space_group: str | None = None
    cell: np.ndarray | None = None
    wavelength: float | None = None
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            if fields[0] == "TITL":
                space_group = fields[-1]
            if fields[0] == "CELL":
                if len(fields) < 7:
                    raise ValueError(
                        f"{filename}:{line_no}: CELL line requires seven values"
                    )
                try:
                    cell = np.asarray(
                        [
                            _parse_float(
                                token,
                                filename=filename,
                                line_no=line_no,
                                field="cell parameter",
                            )
                            for token in fields[1:]
                        ],
                        dtype=np.float64,
                    )
                except ValueError:
                    raise
                wavelength = _parse_float(
                    fields[1],
                    filename=filename,
                    line_no=line_no,
                    field="wavelength",
                )
    if space_group is None:
        raise ValueError(f"{filename}: missing TITL line")
    if cell is None:
        raise ValueError(f"{filename}: missing CELL line")
    if cell.shape[0] < 6:
        raise ValueError(f"{filename}: CELL line has fewer than six parameters")
    return space_group, cell, wavelength


def get_data_from_cif(filename: str) -> tuple[int, np.ndarray, float | None]:
    """Read cell, space-group number and wavelength from a CIF using the gemmi reader."""
    cif = read_cif_data(filename)
    if cif.space_group_number is None:
        raise ValueError(f"{filename}: CIF has no space-group number")
    cell = np.asarray(cif.cell, dtype=np.float64)
    return cif.space_group_number, cell, cif.wavelength


def get_data_from_hkl(filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read HKLF4 reflections, skipping 0 0 0 and 99 99 99 terminator rows."""
    hkl_rows: list[list[int]] = []
    intensities: list[float] = []
    sigmas: list[float] = []
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if len(fields) <= 3:
                continue
            if fields[:3] in (["0", "0", "0"], ["99", "99", "99"]):
                continue
            if len(fields) < 5:
                raise ValueError(
                    f"{filename}:{line_no}: HKLF4 row requires at least five fields"
                )
            hkl_rows.append(
                [
                    _parse_int(
                        fields[0], filename=filename, line_no=line_no, field="h"
                    ),
                    _parse_int(
                        fields[1], filename=filename, line_no=line_no, field="k"
                    ),
                    _parse_int(
                        fields[2], filename=filename, line_no=line_no, field="l"
                    ),
                ]
            )
            intensities.append(
                _parse_float(
                    fields[3], filename=filename, line_no=line_no, field="intensity"
                )
            )
            sigma = _parse_float(
                fields[4], filename=filename, line_no=line_no, field="sigma"
            )
            if sigma <= 0.0:
                raise ValueError(
                    f"{filename}:{line_no}: sigma must be positive for an HKLF4 reflection"
                )
            sigmas.append(sigma)
    if not hkl_rows:
        raise ValueError(f"{filename}: HKL file contains no reflections")
    return (
        np.asarray(hkl_rows, dtype=np.int64),
        np.asarray(intensities, dtype=np.float64),
        np.asarray(sigmas, dtype=np.float64),
    )


class ShelxParser:
    """Parser for SHELX .ins/.cif metadata plus HKLF4 reflection files."""

    @property
    def source(self) -> DataSource:
        """Return the SHELX data-source identifier."""
        return DataSource.SHELX

    def parse(
        self,
        filename: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> PxrdData:
        """Parse SHELX metadata and reflections into validated PXRD data."""
        del percentage_cutoff
        if hklfile is None:
            stem = filename.rsplit(".", 1)[0]
            hklfile = stem + ".hkl"
        suffix = Path(filename).suffix.lower()
        if suffix == ".cif":
            cif = read_cif_data(filename)
            if cif.space_group_number is None:
                raise ValueError(f"{filename}: CIF has no space-group number")
            cell = np.asarray(cif.cell, dtype=np.float64)
            wavelength = cif.wavelength
            space_group = SpaceGroup.from_int_number(cif.space_group_number)
        elif suffix == ".ins":
            space_group_symbol, cell_array, wavelength = get_data_from_ins(filename)
            cell = cell_array[:6]
            space_group = SpaceGroup(space_group_symbol)
        else:
            raise ValueError(
                f"{filename}: unsupported SHELX metadata format {suffix!r}; "
                "expected .ins or .cif"
            )
        hkl, intensities, sigma = get_data_from_hkl(hklfile)
        lattice = Lattice.from_parameters(*cell)
        reciprocal = lattice.reciprocal_lattice_crystallographic.matrix
        d_hkl = 1.0 / np.sqrt(np.sum(np.dot(hkl, reciprocal) ** 2, axis=1))
        d_hkl_sort = np.argsort(-1.0 * d_hkl)
        sorted_sigma = sigma[d_hkl_sort]
        inverse_covariance = np.diag(1.0 / (sorted_sigma**2))
        sg_number = int(space_group.int_number)
        return PxrdData(
            hkl=hkl[d_hkl_sort],
            intensities=intensities[d_hkl_sort],
            inverse_covariance_matrix=inverse_covariance,
            lattice=lattice,
            space_group=space_group,
            sg_number=sg_number,
            source=self.source,
            wavelength=wavelength,
            twotheta=None,
            dspacing=d_hkl[d_hkl_sort],
            sigma=sorted_sigma,
            original_sg_number=sg_number,
            single_crystal=False,
        )
