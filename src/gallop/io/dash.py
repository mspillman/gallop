"""DASH PXRD data parser and small typed file readers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core.lattice import Lattice

from gallop.core.space_group import resolve_space_group
from gallop.io.models import DataSource, PxrdData
from gallop.io.parsing import parse_float, parse_int


def get_dash_inverse_covariance_matrix(
    off_diag_elements: list[list[float]],
    sigma: np.ndarray,
    percentage_cutoff_inv_cov: float = 20,
) -> np.ndarray:
    """Build the DASH inverse-covariance weighting matrix from an ``.hcv`` file.

    DASH's ``.hcv`` representation stores the diagonal standard deviations of
    the inverse covariance matrix together with its off-diagonal correlation
    percentages. Following the historical DASH/GALLOP convention, the returned
    matrix has diagonal ``sigma_i**2`` and off-diagonals
    ``0.01 * sigma_i * sigma_j * correlation_percentage`` for correlations
    whose magnitude reaches the cutoff; the matrix is not an ordinary
    covariance matrix and is not inverted again.
    """
    sigma_array = np.asarray(sigma, dtype=np.float64)
    n_refl = len(off_diag_elements)
    if sigma_array.shape != (n_refl,):
        raise ValueError("sigma length must match the number of reflections")
    matrix = np.zeros((n_refl, n_refl), dtype=np.float64)
    for i in range(n_refl):
        matrix[i, i] += sigma_array[i] ** 2
        if i == n_refl - 1:
            continue
        j = i + 1
        for corr in off_diag_elements[i]:
            if j >= n_refl:
                if float(corr) != 0.0:
                    raise ValueError(
                        "too many non-zero correlation entries for the reflection count"
                    )
                continue
            if abs(float(corr)) >= percentage_cutoff_inv_cov:
                matrix[i, j] = 0.01 * sigma_array[i] * sigma_array[j] * float(corr)
                matrix[j, i] += matrix[i, j]
            j += 1
    return matrix


def read_dash_hcv(
    filename: str, percentage_cutoff_inv_cov: float = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a DASH .hcv file into hkl, intensity, sigma and inverse covariance weighting arrays."""
    hkl_rows: list[list[int]] = []
    intensities: list[float] = []
    sigma_values: list[float] = []
    correlations: list[list[float]] = []
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            if len(fields) < 6:
                raise ValueError(
                    f"{filename}:{line_no}: expected at least 6 hcv fields, "
                    f"found {len(fields)}"
                )
            hkl_rows.append(
                [
                    parse_int(fields[0], filename=filename, line_no=line_no, field="h"),
                    parse_int(fields[1], filename=filename, line_no=line_no, field="k"),
                    parse_int(fields[2], filename=filename, line_no=line_no, field="l"),
                ]
            )
            intensities.append(
                parse_float(
                    fields[3], filename=filename, line_no=line_no, field="intensity"
                )
            )
            sigma_values.append(
                parse_float(
                    fields[4], filename=filename, line_no=line_no, field="sigma"
                )
            )
            parse_int(
                fields[5], filename=filename, line_no=line_no, field="peak number"
            )
            row_correlations = [
                parse_float(
                    token,
                    filename=filename,
                    line_no=line_no,
                    field="correlation",
                )
                for token in fields[6:]
            ]
            correlations.append(row_correlations)
    if not hkl_rows:
        raise ValueError(f"{filename}: hcv file contains no reflections")
    n_refl = len(hkl_rows)
    for index, row_correlations in enumerate(correlations):
        allowed = n_refl - 1 - index
        extras = row_correlations[max(allowed, 0) :]
        if len(row_correlations) > max(allowed, 0) and any(
            value != 0.0 for value in extras
        ):
            raise ValueError(
                f"{filename}: reflection {index + 1} has more non-zero correlations "
                "than remaining reflections"
            )
    hkl = np.asarray(hkl_rows, dtype=np.int64)
    intensity = np.asarray(intensities, dtype=np.float64)
    sigma = np.asarray(sigma_values, dtype=np.float64)
    trimmed_correlations = [
        row_correlations[: max(n_refl - 1 - index, 0)]
        for index, row_correlations in enumerate(correlations)
    ]
    inverse_covariance = get_dash_inverse_covariance_matrix(
        trimmed_correlations,
        sigma,
        percentage_cutoff_inv_cov=percentage_cutoff_inv_cov,
    )
    return hkl, intensity, sigma, inverse_covariance


def read_dash_dsl(filename: str) -> float:
    """Read the radiation wavelength from a DASH .dsl file."""
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if "rad" in fields:
                if len(fields) < 2:
                    raise ValueError(
                        f"{filename}:{line_no}: radiation line is missing a wavelength"
                    )
                return parse_float(
                    fields[1], filename=filename, line_no=line_no, field="wavelength"
                )
    raise ValueError(f"{filename}: no radiation wavelength ('rad') line found")


def read_dash_tic(filename: str) -> np.ndarray:
    """Read the two-theta positions for each reflection from a DASH .tic file."""
    twotheta: list[float] = []
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            if len(fields) < 4:
                raise ValueError(
                    f"{filename}:{line_no}: expected at least 4 tic fields, "
                    f"found {len(fields)}"
                )
            twotheta.append(
                parse_float(
                    fields[3], filename=filename, line_no=line_no, field="two-theta"
                )
            )
    if not twotheta:
        raise ValueError(f"{filename}: tic file contains no reflections")
    return np.asarray(twotheta, dtype=np.float64)


def read_dash_pik(
    filename: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a DASH .pik file into profile, baseline-peak and contributing-count arrays."""
    profile_rows: list[list[float]] = []
    contributing_counts: list[int] = []
    peak_entries: dict[int, list[tuple[float, float]]] = {}
    pending_tokens: list[str] = []
    pending_pairs = 0
    current_twotheta = 0.0
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            if pending_pairs:
                pending_tokens.extend(fields)
                expected = pending_pairs * 2
                if len(pending_tokens) < expected:
                    continue
                if len(pending_tokens) > expected:
                    raise ValueError(
                        f"{filename}:{line_no}: too many peak-profile tokens "
                        f"(expected {expected})"
                    )
                for pair_index in range(pending_pairs):
                    key = parse_int(
                        pending_tokens[2 * pair_index],
                        filename=filename,
                        line_no=line_no,
                        field="peak index",
                    )
                    value = parse_float(
                        pending_tokens[2 * pair_index + 1],
                        filename=filename,
                        line_no=line_no,
                        field="peak coefficient",
                    )
                    if key <= 0:
                        raise ValueError(
                            f"{filename}:{line_no}: peak index must be positive"
                        )
                    peak_entries.setdefault(key, []).append((current_twotheta, value))
                pending_pairs = 0
                pending_tokens = []
                continue
            if len(fields) != 4:
                raise ValueError(
                    f"{filename}:{line_no}: expected 4 profile fields, "
                    f"found {len(fields)}"
                )
            row = [
                parse_float(
                    fields[0], filename=filename, line_no=line_no, field="two-theta"
                ),
                parse_float(
                    fields[1], filename=filename, line_no=line_no, field="intensity"
                ),
                parse_float(fields[2], filename=filename, line_no=line_no, field="esd"),
            ]
            count = parse_int(
                fields[3], filename=filename, line_no=line_no, field="peak count"
            )
            if count < 0:
                raise ValueError(
                    f"{filename}:{line_no}: peak count must be non-negative"
                )
            profile_rows.append(row)
            contributing_counts.append(count)
            current_twotheta = row[0]
            if count > 0:
                pending_pairs = count
                pending_tokens = []
    if pending_pairs:
        raise ValueError(f"{filename}: truncated peak-profile data at end of file")
    if not profile_rows:
        raise ValueError(f"{filename}: pik file contains no profile points")
    profile = np.asarray(profile_rows, dtype=np.float64)
    n_points = profile.shape[0]
    sorted_peak_keys = sorted(peak_entries)
    baseline_peaks = np.zeros((len(sorted_peak_keys), n_points), dtype=np.float64)
    for row_index, peak_key in enumerate(sorted_peak_keys):
        entries = peak_entries[peak_key]
        first_twotheta = entries[0][0]
        matches = np.where(profile[:, 0] == first_twotheta)[0]
        if matches.size == 0:
            raise ValueError(
                f"{filename}: peak {peak_key} profile position not in profile"
            )
        start = int(matches[0])
        end = start + len(entries)
        if end > n_points:
            raise ValueError(
                f"{filename}: peak {peak_key} profile extends beyond profile points"
            )
        baseline_peaks[row_index, start:end] += np.asarray(
            [entry[1] for entry in entries], dtype=np.float64
        )
    n_contributing = np.asarray(contributing_counts, dtype=np.int64)
    return profile, baseline_peaks, n_contributing


@dataclass(frozen=True, slots=True)
class _SdiMetadata:
    """Space-group, cell and file-reference metadata read from a DASH .sdi file."""

    hcv_path: str
    pik_path: str
    tic_path: str
    dsl_path: str
    unit_cell: np.ndarray
    sg_number: int
    sg_setting: str | None
    sg_dash_number: int
    sg_hermann_mauguin: str | None
    pawley_chi_sq: float | None
    single_crystal: bool


def _parse_dash_space_group(
    fields: list[str], *, filename: str, line_no: int
) -> tuple[int, str | None, int, str | None]:
    """Parse a DASH SpaceGroup line into IT number, raw setting, DASH number and H-M symbol."""
    if len(fields) < 3:
        raise ValueError(f"{filename}:{line_no}: malformed SpaceGroup line")
    dash_number = parse_int(
        fields[1], filename=filename, line_no=line_no, field="DASH space-group number"
    )
    token = fields[2]
    hermann_mauguin = " ".join(fields[3:]).strip() or None
    if ":" in token:
        it_token, setting_token = token.split(":", 1)
        setting_token = setting_token.strip()
        if not it_token or not setting_token:
            raise ValueError(
                f"{filename}:{line_no}: malformed space-group token {token!r}"
            )
        sg_number = parse_int(
            it_token, filename=filename, line_no=line_no, field="space-group number"
        )
        sg_setting: str | None = setting_token
    else:
        sg_number = parse_int(
            token, filename=filename, line_no=line_no, field="space-group number"
        )
        sg_setting = None
    return sg_number, sg_setting, dash_number, hermann_mauguin


def _read_sdi_metadata(filename: str) -> _SdiMetadata:
    """Read DASH .sdi file references, cell, space group and Pawley status."""
    base_dir = Path(filename).resolve().parent
    references: dict[str, str] = {}
    unit_cell: np.ndarray | None = None
    sg_number: int | None = None
    sg_setting: str | None = None
    sg_dash_number: int | None = None
    sg_hermann_mauguin: str | None = None
    pawley_chi_sq: float | None = None
    single_crystal = False
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            key = fields[0]
            if key in {"HCV", "PIK", "TIC", "DSL"}:
                if len(fields) < 2:
                    raise ValueError(f"{filename}:{line_no}: missing {key} filename")
                referenced = " ".join(fields[1:]).strip().strip('"')
                referenced = referenced.replace("\\", "/")
                while referenced.startswith("./"):
                    referenced = referenced[2:]
                references[key] = str(base_dir / referenced)
            elif key == "Cell":
                if len(fields) < 7:
                    raise ValueError(
                        f"{filename}:{line_no}: Cell line requires six parameters"
                    )
                unit_cell = np.asarray(
                    [
                        parse_float(
                            token,
                            filename=filename,
                            line_no=line_no,
                            field="cell parameter",
                        )
                        for token in fields[1:7]
                    ],
                    dtype=np.float64,
                )
            elif key == "SpaceGroup":
                (
                    sg_number,
                    sg_setting,
                    sg_dash_number,
                    sg_hermann_mauguin,
                ) = _parse_dash_space_group(fields, filename=filename, line_no=line_no)
            elif key == "PawleyChiSq":
                if len(fields) < 2:
                    raise ValueError(f"{filename}:{line_no}: missing PawleyChiSq value")
                pawley_chi_sq = parse_float(
                    fields[1],
                    filename=filename,
                    line_no=line_no,
                    field="Pawley chi-squared",
                )
            elif key == "Single":
                single_crystal = True
    missing = [key for key in ("HCV", "PIK", "TIC", "DSL") if key not in references]
    if missing:
        raise ValueError(
            f"{filename}: missing referenced file line(s) for {', '.join(missing)}"
        )
    if unit_cell is None:
        raise ValueError(f"{filename}: missing Cell metadata")
    if sg_number is None or sg_dash_number is None:
        raise ValueError(f"{filename}: missing SpaceGroup metadata")
    for key in ("HCV", "PIK", "TIC", "DSL"):
        referenced_path = Path(references[key])
        if not referenced_path.is_file():
            raise FileNotFoundError(
                f"{filename}: referenced {key} file not found: {referenced_path}"
            )
    return _SdiMetadata(
        hcv_path=references["HCV"],
        pik_path=references["PIK"],
        tic_path=references["TIC"],
        dsl_path=references["DSL"],
        unit_cell=unit_cell,
        sg_number=sg_number,
        sg_setting=sg_setting,
        sg_dash_number=sg_dash_number,
        sg_hermann_mauguin=sg_hermann_mauguin,
        pawley_chi_sq=pawley_chi_sq,
        single_crystal=single_crystal,
    )


class DashParser:
    """Parser for DASH .sdi data sets with associated .hcv, .pik, .tic and .dsl files."""

    @property
    def source(self) -> DataSource:
        """Return the DASH data-source identifier."""
        return DataSource.DASH

    def parse(
        self,
        filename: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> PxrdData:
        """Parse one DASH data set into validated PXRD data."""
        del hklfile
        metadata = _read_sdi_metadata(filename)
        wavelength = read_dash_dsl(metadata.dsl_path)
        hkl, intensities, sigma, inverse_covariance = read_dash_hcv(
            metadata.hcv_path, percentage_cutoff_inv_cov=percentage_cutoff
        )
        twotheta = read_dash_tic(metadata.tic_path)
        profile, baseline_peaks, n_contributing = read_dash_pik(metadata.pik_path)
        lattice = Lattice.from_parameters(*metadata.unit_cell)
        try:
            space_group = resolve_space_group(
                it_number=metadata.sg_number,
                setting=metadata.sg_setting,
                hermann_mauguin=metadata.sg_hermann_mauguin,
                lattice=lattice,
            )
        except ValueError as exc:
            # DASH files may use short H-M aliases (e.g. "P 21/n") while
            # supplying the unambiguous IT number and setting token separately.
            # Only fall back for an unknown H-M spelling; inconsistent metadata
            # must still fail rather than being silently coerced.
            is_unknown_symbol = str(exc).startswith(
                "unknown Hermann-Mauguin space-group symbol"
            )
            if metadata.sg_setting is None or not is_unknown_symbol:
                raise ValueError(f"{filename}: {exc}") from exc
            try:
                space_group = resolve_space_group(
                    it_number=metadata.sg_number,
                    setting=metadata.sg_setting,
                    lattice=lattice,
                )
            except ValueError:
                raise ValueError(f"{filename}: {exc}") from exc
        return PxrdData(
            hkl=hkl,
            intensities=intensities,
            inverse_covariance_matrix=inverse_covariance,
            lattice=lattice,
            space_group=space_group,
            sg_number=space_group.int_number,
            source=self.source,
            wavelength=wavelength,
            twotheta=twotheta,
            dspacing=None,
            sigma=sigma,
            profile=profile,
            baseline_peaks=baseline_peaks,
            n_contributing_peaks=n_contributing.astype(np.float64),
            pawley_chi_sq=metadata.pawley_chi_sq,
            sg_setting=metadata.sg_setting,
            sg_dash_number=metadata.sg_dash_number,
            sg_hermann_mauguin=metadata.sg_hermann_mauguin,
            original_sg_number=space_group.int_number,
            unit_cell=metadata.unit_cell,
            single_crystal=metadata.single_crystal,
        )
