"""TOPAS Pawley output parser and covariance-matrix helper."""

from __future__ import annotations

import numpy as np
from pymatgen.core.lattice import Lattice

from gallop.core.space_group import resolve_space_group
from gallop.io.models import DataSource, PxrdData


def get_TOPAS_matrix(lines: list[list[str]]) -> np.ndarray:
    """Parse covariance-matrix rows from a TOPAS output file into a numpy array."""
    matrix: list[list[float]] = []
    for line_no, line in enumerate(lines, start=1):
        if len(line) < 2:
            raise ValueError(f"malformed TOPAS covariance row {line_no}: {line!r}")
        row: list[float] = []
        for item in line[2:]:
            try:
                row.append(float(item))
            except ValueError:
                minus_indices = [i for i, char in enumerate(item) if char == "-"]
                split = item.split("-")
                if len(minus_indices) > 1 and len(split) >= 3:
                    row.append(-1.0 * float(split[1]))
                    row.append(-1.0 * float(split[2]))
                elif len(split) >= 2 and split[0]:
                    row.append(float(split[0]))
                    row.append(-1.0 * float(split[1]))
                else:
                    raise ValueError(
                        f"malformed TOPAS covariance value {item!r} on row {line_no}"
                    ) from None
        matrix.append(row)
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("TOPAS covariance matrix must be two-dimensional")
    return array


class TopasParser:
    """Parser for TOPAS Pawley refinement output files."""

    @property
    def source(self) -> DataSource:
        """Return the TOPAS data-source identifier."""
        return DataSource.TOPAS

    def parse(
        self,
        filename: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> PxrdData:
        """Parse one TOPAS output file into validated PXRD data."""
        del hklfile, percentage_cutoff
        lines: list[list[str]] = []
        with open(filename, encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                fields = raw_line.split()
                if fields:
                    lines.append(fields)
                else:
                    lines.append([])
        cell: dict[str, float] = {}
        hkl_rows: list[list[int]] = []
        multiplicities: list[int] = []
        dspacing_values: list[float] = []
        twotheta_values: list[float] = []
        intensities: list[float] = []
        covariance_matrix: np.ndarray | None = None
        wavelength: float | None = None
        space_group_name: str | None = None
        for i, line in enumerate(lines):
            line_no = i + 1
            if not line:
                continue
            if "la" in line and "lo" in line:
                wavelength = self._parse_float(
                    line[-1], filename=filename, line_no=line_no, field="wavelength"
                )
            if len(line) == 2:
                if line[0] in {"a", "b", "c", "al", "be", "ga"}:
                    cell[line[0]] = self._parse_float(
                        line[1].split("_")[0].strip("`"),
                        filename=filename,
                        line_no=line_no,
                        field=f"cell {line[0]}",
                    )
            if "space_group" in line:
                space_group_name = " ".join(line[1:]).strip('"')
                if not space_group_name:
                    raise ValueError(f"{filename}:{line_no}: missing space-group value")
            if len(line) == 8 and "@" in line:
                hkl_rows.append(
                    [
                        self._parse_int(
                            line[0],
                            filename=filename,
                            line_no=line_no,
                            field="h",
                        ),
                        self._parse_int(
                            line[1],
                            filename=filename,
                            line_no=line_no,
                            field="k",
                        ),
                        self._parse_int(
                            line[2],
                            filename=filename,
                            line_no=line_no,
                            field="l",
                        ),
                    ]
                )
                multiplicity_value = self._parse_int(
                    line[3],
                    filename=filename,
                    line_no=line_no,
                    field="multiplicity",
                )
                if multiplicity_value <= 0:
                    raise ValueError(
                        f"{filename}:{line_no}: multiplicity must be positive"
                    )
                multiplicities.append(multiplicity_value)
                dspacing_values.append(
                    self._parse_float(
                        line[4],
                        filename=filename,
                        line_no=line_no,
                        field="d-spacing",
                    )
                )
                twotheta_values.append(
                    self._parse_float(
                        line[5],
                        filename=filename,
                        line_no=line_no,
                        field="two-theta",
                    )
                )
                intensity_field = line[-1]
                intensity_tokens = intensity_field.split("`_")
                if not intensity_tokens or not intensity_tokens[0]:
                    raise ValueError(
                        f"{filename}:{line_no}: malformed intensity field "
                        f"{intensity_field!r}"
                    )
                intensities.append(
                    self._parse_float(
                        intensity_tokens[0],
                        filename=filename,
                        line_no=line_no,
                        field="intensity",
                    )
                )
            elif "C_matrix" in line:
                if i + 2 >= len(lines):
                    raise ValueError(
                        f"{filename}:{line_no}: truncated C_matrix section"
                    )
                n_peaks = self._parse_int(
                    lines[i + 2][-1] if lines[i + 2] else "",
                    filename=filename,
                    line_no=line_no,
                    field="C_matrix peak count",
                )
                if n_peaks <= 0:
                    raise ValueError(
                        f"{filename}:{line_no}: C_matrix peak count must be positive"
                    )
                matrix_lines = lines[i + 3 : i + 2 + n_peaks + 1]
                if len(matrix_lines) != n_peaks:
                    raise ValueError(
                        f"{filename}:{line_no}: C_matrix has {len(matrix_lines)} "
                        f"rows, expected {n_peaks}"
                    )
                covariance_matrix = get_TOPAS_matrix(matrix_lines)
        missing_cell = [
            key for key in ("a", "b", "c", "al", "be", "ga") if key not in cell
        ]
        if missing_cell:
            raise ValueError(
                f"{filename}: missing cell parameter(s): {', '.join(missing_cell)}"
            )
        if wavelength is None:
            raise ValueError(f"{filename}: missing wavelength line")
        if space_group_name is None:
            raise ValueError(f"{filename}: missing space-group line")
        if not hkl_rows:
            raise ValueError(f"{filename}: no Pawley reflections found")
        if covariance_matrix is None:
            raise ValueError(f"{filename}: missing C_matrix covariance section")
        if covariance_matrix.shape != (len(hkl_rows), len(hkl_rows)):
            raise ValueError(
                f"{filename}: covariance matrix shape {covariance_matrix.shape} "
                f"does not match {len(hkl_rows)} reflections"
            )
        hkl = np.asarray(hkl_rows, dtype=np.int64)
        multiplicity_array = np.asarray(multiplicities, dtype=np.float64)
        twotheta = np.asarray(twotheta_values, dtype=np.float64)
        intensity = np.asarray(intensities, dtype=np.float64)
        intensity_mult_corrected = intensity / multiplicity_array
        covariance_mult_corrected = (
            np.diag(1.0 / multiplicity_array)
            @ covariance_matrix
            @ np.diag(1.0 / multiplicity_array)
        )
        try:
            inverse_covariance = np.linalg.inv(covariance_mult_corrected)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                f"{filename}: covariance matrix is not invertible: {exc}"
            ) from exc
        unit_cell = np.asarray(
            [
                cell["a"],
                cell["b"],
                cell["c"],
                cell["al"],
                cell["be"],
                cell["ga"],
            ],
            dtype=np.float64,
        )
        lattice = Lattice.from_parameters(*unit_cell)
        space_group = resolve_space_group(
            hermann_mauguin=space_group_name, lattice=lattice
        )
        sg_number = space_group.int_number
        return PxrdData(
            hkl=hkl,
            intensities=intensity_mult_corrected,
            inverse_covariance_matrix=inverse_covariance,
            lattice=lattice,
            space_group=space_group,
            sg_number=sg_number,
            source=self.source,
            wavelength=wavelength,
            twotheta=twotheta,
            dspacing=None,
            sigma=None,
            sg_setting=space_group.choice or None,
            sg_hermann_mauguin=space_group_name,
            original_sg_number=sg_number,
            single_crystal=False,
        )

    @staticmethod
    def _parse_float(token: str, *, filename: str, line_no: int, field: str) -> float:
        """Parse one numeric token with file and line context on failure."""
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(
                f"{filename}:{line_no}: invalid {field} value {token!r}"
            ) from exc
        if not np.isfinite(value):
            raise ValueError(
                f"{filename}:{line_no}: non-finite {field} value {token!r}"
            )
        return value

    @staticmethod
    def _parse_int(token: str, *, filename: str, line_no: int, field: str) -> int:
        """Parse one integer token with file and line context on failure."""
        try:
            return int(token)
        except ValueError as exc:
            raise ValueError(
                f"{filename}:{line_no}: invalid {field} value {token!r}"
            ) from exc
