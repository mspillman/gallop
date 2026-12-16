"""DASH and Gaussian Z-matrix readers and boundary conversion to core fragments."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from gallop.core.fragments import Fragment
from gallop.io.models import ZMatrixData

logger = logging.getLogger(__name__)


def _parse_float(token: str, *, filename: str, line_no: int, field: str) -> float:
    """Parse one finite floating-point Z-matrix token with file/line context."""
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
    """Parse one integer Z-matrix token with file/line context."""
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(
            f"{filename}:{line_no}: invalid {field} value {token!r}"
        ) from exc


def read_dash_zmatrix(filename: str) -> ZMatrixData:
    """Read a DASH-format Z-matrix file into a validated ZMatrixData record."""
    elements: list[str] = []
    bond_lengths: list[float] = []
    bond_connections: list[int] = []
    bond_refinable: list[int] = []
    angles: list[float] = []
    angle_connections: list[int] = []
    angle_refinable: list[int] = []
    torsions: list[float] = []
    torsion_connections: list[int] = []
    torsion_refinable: list[int] = []
    occupancies: list[float] = []
    atom_names: list[str] = []
    dw_factors: dict[str, float] = {}
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if line_no <= 3:
                continue
            fields = raw_line.split()
            if not fields:
                continue
            if len(fields) < 14:
                raise ValueError(
                    f"{filename}:{line_no}: expected at least 14 Z-matrix fields, "
                    f"found {len(fields)}"
                )
            element = fields[0]
            elements.append(element)
            bond_lengths.append(
                _parse_float(
                    fields[1], filename=filename, line_no=line_no, field="bond length"
                )
            )
            bond_refinable.append(
                _parse_int(
                    fields[2], filename=filename, line_no=line_no, field="bond flag"
                )
            )
            angles.append(
                _parse_float(
                    fields[3], filename=filename, line_no=line_no, field="bond angle"
                )
            )
            angle_refinable.append(
                _parse_int(
                    fields[4], filename=filename, line_no=line_no, field="angle flag"
                )
            )
            torsions.append(
                _parse_float(
                    fields[5], filename=filename, line_no=line_no, field="torsion"
                )
            )
            torsion_refinable.append(
                _parse_int(
                    fields[6], filename=filename, line_no=line_no, field="torsion flag"
                )
            )
            bond_connections.append(
                _parse_int(
                    fields[7],
                    filename=filename,
                    line_no=line_no,
                    field="bond connection",
                )
            )
            angle_connections.append(
                _parse_int(
                    fields[8],
                    filename=filename,
                    line_no=line_no,
                    field="angle connection",
                )
            )
            torsion_connections.append(
                _parse_int(
                    fields[9],
                    filename=filename,
                    line_no=line_no,
                    field="torsion connection",
                )
            )
            if element not in dw_factors:
                dw_factors[element] = _parse_float(
                    fields[10],
                    filename=filename,
                    line_no=line_no,
                    field="Debye-Waller factor",
                )
            occupancies.append(
                _parse_float(
                    fields[11],
                    filename=filename,
                    line_no=line_no,
                    field="occupancy",
                )
            )
            atom_names.append(fields[13])
    if not elements:
        raise ValueError(f"{filename}: Z-matrix contains no atoms")
    coords = np.asarray([bond_lengths, angles, torsions], dtype=np.float64).T
    return ZMatrixData(
        elements=tuple(elements),
        coords=coords,
        bond_connection=np.asarray(bond_connections, dtype=np.int64),
        angle_connection=np.asarray(angle_connections, dtype=np.int64),
        torsion_connection=np.asarray(torsion_connections, dtype=np.int64),
        bond_refinable=np.asarray(bond_refinable, dtype=np.int64),
        angle_refinable=np.asarray(angle_refinable, dtype=np.int64),
        torsion_refinable=np.asarray(torsion_refinable, dtype=np.int64),
        occus=np.asarray(occupancies, dtype=np.float64),
        atom_names=tuple(atom_names),
        dw_factors=dw_factors,
    )


def read_gaussian_zmatrix(filename: str) -> ZMatrixData:
    """Read a Gaussian-format Z-matrix file into a validated ZMatrixData record."""
    variables_dict: dict[str, float] = {}
    zmatrix_rows: list[list[str]] = []
    variables = False
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            if variables:
                if "=" in fields[0]:
                    name_part, _, value_part = fields[0].partition("=")
                    if value_part:
                        value_token = value_part
                        if value_token.endswith("="):
                            value_token = value_token[:-1]
                        if not value_token and len(fields) > 1:
                            value_token = fields[1]
                    elif len(fields) > 1:
                        value_token = fields[1]
                    else:
                        raise ValueError(
                            f"{filename}:{line_no}: malformed variable definition"
                        )
                    variables_dict[name_part] = _parse_float(
                        value_token,
                        filename=filename,
                        line_no=line_no,
                        field="variable",
                    )
                else:
                    if len(fields) < 2:
                        raise ValueError(
                            f"{filename}:{line_no}: malformed variable definition"
                        )
                    variables_dict[fields[0]] = _parse_float(
                        fields[1],
                        filename=filename,
                        line_no=line_no,
                        field="variable",
                    )
                continue
            if fields[0] == "Variables:":
                variables = True
                continue
            if fields[0].endswith(":"):
                continue
            row = list(fields)
            if len(row) < 7:
                padding = []
                for missing_index in range(7 - len(row)):
                    padding.append("0" if missing_index % 2 == 0 else "0.000")
                row.extend(padding)
            zmatrix_rows.append(row)
    if not zmatrix_rows:
        raise ValueError(f"{filename}: Gaussian Z-matrix contains no atoms")
    resolved_rows: list[list[str]] = []
    for row in zmatrix_rows:
        resolved = [
            str(variables_dict[token]) if token in variables_dict else token
            for token in row
        ]
        resolved_rows.append(resolved)
    elements = [row[0] for row in resolved_rows]
    bond_connection = np.asarray(
        [
            _parse_int(
                row[1], filename=filename, line_no=index + 1, field="bond connection"
            )
            for index, row in enumerate(resolved_rows)
        ],
        dtype=np.int64,
    )
    angle_connection = np.asarray(
        [
            _parse_int(
                row[3], filename=filename, line_no=index + 1, field="angle connection"
            )
            for index, row in enumerate(resolved_rows)
        ],
        dtype=np.int64,
    )
    torsion_connection = np.asarray(
        [
            _parse_int(
                row[5], filename=filename, line_no=index + 1, field="torsion connection"
            )
            for index, row in enumerate(resolved_rows)
        ],
        dtype=np.int64,
    )
    bond = np.asarray(
        [
            _parse_float(
                row[2], filename=filename, line_no=index + 1, field="bond length"
            )
            for index, row in enumerate(resolved_rows)
        ]
    )
    angle = np.asarray(
        [
            _parse_float(
                row[4], filename=filename, line_no=index + 1, field="bond angle"
            )
            for index, row in enumerate(resolved_rows)
        ]
    )
    torsion = np.asarray(
        [
            _parse_float(row[6], filename=filename, line_no=index + 1, field="torsion")
            for index, row in enumerate(resolved_rows)
        ]
    )
    coords = np.vstack([bond, angle, torsion]).T
    atom_names = tuple(
        f"{element}{index + 1}" for index, element in enumerate(elements)
    )
    return ZMatrixData(
        elements=tuple(elements),
        coords=coords,
        bond_connection=bond_connection,
        angle_connection=angle_connection,
        torsion_connection=torsion_connection,
        bond_refinable=np.zeros_like(bond_connection),
        angle_refinable=np.zeros_like(angle_connection),
        torsion_refinable=np.zeros_like(torsion_connection),
        occus=np.ones(len(elements), dtype=np.float64),
        atom_names=atom_names,
        dw_factors={},
    )


def load_zmatrix_data(filename: str, zmformat: str = "DASH") -> ZMatrixData:
    """Read a Z-matrix file in the requested format into a validated data record."""
    folded = zmformat.lower()
    if folded == "dash":
        return read_dash_zmatrix(filename)
    if folded == "gaussian":
        return read_gaussian_zmatrix(filename)
    raise ValueError(
        f"{filename}: unsupported Z-matrix format {zmformat!r}; choose DASH or Gaussian"
    )


def fragment_from_zmatrix(data: ZMatrixData, filename: str | None = None) -> Fragment:
    """Convert a validated ZMatrixData record into a core Fragment representation."""
    fragment = Fragment()
    fragment.filename = "" if filename is None else filename
    fragment.elements = list(data.elements)
    fragment.coords = np.array(data.coords, dtype=np.float64, copy=True)
    fragment.bond_connection = np.array(data.bond_connection, dtype=np.int64, copy=True)
    fragment.angle_connection = np.array(
        data.angle_connection, dtype=np.int64, copy=True
    )
    fragment.torsion_connection = np.array(
        data.torsion_connection, dtype=np.int64, copy=True
    )
    fragment.bond_refinable = np.array(data.bond_refinable, dtype=np.int64, copy=True)
    fragment.angle_refinable = np.array(data.angle_refinable, dtype=np.int64, copy=True)
    fragment.torsion_refinable = np.array(
        data.torsion_refinable, dtype=np.int64, copy=True
    )
    fragment.occus = np.array(data.occus, dtype=np.float64, copy=True)
    fragment.atom_names = list(data.atom_names)
    fragment.dw_factors = dict(data.dw_factors)
    fragment.coords_radians = fragment.zm_angles_to_radians(fragment.coords)
    fragment.bond_refinable_indices = np.where(fragment.bond_refinable == 1)[0]
    fragment.angle_refinable_indices = np.where(fragment.angle_refinable == 1)[0]
    fragment.torsion_refinable_indices = np.where(fragment.torsion_refinable == 1)[0]
    fragment.remove_H_from_zm()
    fragment.coords_radians_no_H = fragment.zm_angles_to_radians(fragment.coords_no_H)
    fragment.bond_connection -= 1
    fragment.angle_connection -= 1
    fragment.torsion_connection -= 1
    fragment.bond_connection_no_H -= 1
    fragment.angle_connection_no_H -= 1
    fragment.torsion_connection_no_H -= 1
    fragment.initial_cartesian = fragment.zm_to_cart(
        fragment.coords_radians,
        fragment.bond_connection,
        fragment.angle_connection,
        fragment.torsion_connection,
    )
    try:
        fragment.initial_cartesian_no_H = fragment.zm_to_cart(
            fragment.coords_radians_no_H,
            fragment.bond_connection_no_H,
            fragment.angle_connection_no_H,
            fragment.torsion_connection_no_H,
        )
        fragment.H_atom_torsion_defs = False
    except IndexError:
        logger.error(
            "Error in Z-matrix %s: check to see if refinable torsions are "
            "defined in terms of hydrogen atoms in original Z-matrix",
            fragment.filename,
        )
        logger.error(
            "All atoms refinable torsions = %s",
            fragment.torsion_refinable.sum(),
        )
        logger.error(
            "Non-H atoms refinable torsions = %s",
            fragment.torsion_refinable_no_H.sum(),
        )
        fragment.H_atom_torsion_defs = True
    if fragment.bond_refinable.sum() > 0:
        logger.warning("refinable bonds not yet supported")
    if fragment.angle_refinable.sum() > 0:
        logger.warning("refinable angles not yet supported")
    fragment.get_degrees_of_freedom()
    fragment.initial_D2 = fragment.get_initial_D2_for_torch(
        fragment.coords_radians, fragment.torsion_refinable_indices
    )
    fragment.initial_D2_no_H = fragment.get_initial_D2_for_torch(
        fragment.coords_radians_no_H, fragment.torsion_refinable_indices_no_H
    )
    return fragment


def read_fragment(filename: str, zmformat: str = "DASH") -> Fragment:
    """Read a Z-matrix file and return the converted core Fragment."""
    data = load_zmatrix_data(filename, zmformat)
    return fragment_from_zmatrix(data, filename=filename)


def add_zmatrix(
    crystal: Any, filename: str, verbose: bool = True, zmformat: str = "DASH"
) -> None:
    """Read a Z-matrix file and append the resulting Fragment to a Crystal."""
    fragment = read_fragment(filename, zmformat=zmformat)
    crystal.zmatrices.append(fragment)
    if verbose:
        logger.info("Added Z-matrix with %s", crystal.zmatrices[-1])
