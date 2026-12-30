"""GSAS-II project parser and covariance reconstruction helpers.

GSAS-II stores ``.gpx`` project files as Python pickle streams. Reading a
``.gpx`` file therefore executes pickle instructions and can run arbitrary code;
only open ``.gpx`` files from a trusted source.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
from pymatgen.core.lattice import Lattice

from gallop.core.space_group import resolve_space_group
from gallop.io.models import DataSource, PxrdData


class GsasParser:
    """Parser for GSAS-II .gpx Pawley refinement projects."""

    @property
    def source(self) -> DataSource:
        """Return the GSAS data-source identifier."""
        return DataSource.GSAS

    def parse(
        self,
        filename: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> PxrdData:
        """Parse one trusted GSAS-II .gpx project into validated PXRD data."""
        del hklfile
        data, names = index_gpx(filename)
        try:
            instrument_params = data[names[-2][0]][names[-2][4]][0]
            phase = data["Phases"][names[-1][-1]]
            general = phase["General"]
            space_group_name = general["SGData"]["SpGrp"]
            cell_values = general["Cell"][1:-1]
            pawley_reflections = phase["Pawley ref"]
            covariance = data["Covariance"]["data"]
            vary_list = covariance["varyList"]
            vary_list_start = covariance["varyListStart"]
            covariance_matrix = covariance["covMatrix"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"{filename}: malformed GSAS-II project structure: {exc}"
            ) from exc
        if "Lam" in instrument_params:
            wavelength = float(instrument_params["Lam"][1])
        elif "Lam1" in instrument_params:
            wavelength = float(instrument_params["Lam1"][1])
        else:
            raise ValueError(f"{filename}: instrument section has no wavelength")
        if len(cell_values) != 6:
            raise ValueError(f"{filename}: phase cell must contain six parameters")
        if not pawley_reflections:
            raise ValueError(f"{filename}: phase has no Pawley reflections")
        hkl_rows: list[list[int]] = []
        dspacing: list[float] = []
        intensities: list[float] = []
        for row in pawley_reflections:
            if len(row) < 6:
                raise ValueError(f"{filename}: malformed Pawley reflection row {row!r}")
            hkl_rows.append([int(value) for value in row[:3]])
            dspacing.append(float(row[4]))
            intensities.append(float(row[-2]))
        hkl = np.asarray(hkl_rows, dtype=np.int64)
        dspacing_array = np.asarray(dspacing, dtype=np.float64)
        intensity_array = np.asarray(intensities, dtype=np.float64)
        try:
            intensities_mod, inverse_covariance = get_gsas_inv_cov_matrix(
                np.asarray(covariance_matrix, dtype=np.float64),
                list(vary_list_start),
                list(vary_list),
                intensity_array,
                percentage_cutoff_inv_cov=percentage_cutoff,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(
                f"{filename}: could not reconstruct GSAS covariance matrix: {exc}"
            ) from exc
        unit_cell = np.asarray(
            [float(value) for value in cell_values], dtype=np.float64
        )
        lattice = Lattice.from_parameters(*unit_cell)
        space_group = resolve_space_group(
            hermann_mauguin=space_group_name, lattice=lattice
        )
        sg_number = space_group.int_number
        try:
            profile = extract_gpx_profile(filename)
        except (OSError, EOFError):
            profile = None
        profile_array = None
        if profile is not None:
            profile_array = np.column_stack(
                [profile["x"], profile["observed"], profile["sigma"]]
            )
        return PxrdData(
            hkl=hkl,
            intensities=intensities_mod,
            inverse_covariance_matrix=inverse_covariance,
            lattice=lattice,
            space_group=space_group,
            sg_number=sg_number,
            source=self.source,
            wavelength=wavelength,
            twotheta=None,
            dspacing=dspacing_array,
            sigma=None,
            profile=profile_array,
            sg_setting=space_group.choice or None,
            sg_hermann_mauguin=space_group_name,
            original_sg_number=sg_number,
            single_crystal=False,
        )


def index_gpx(GPXfile: str) -> tuple[dict[str, Any], list[list[Any]]]:
    """Read a trusted GSAS-II .gpx pickle stream into an indexed project dictionary.

    The file is opened with ``pickle.load``; only trusted files may be passed
    because pickle can execute arbitrary code.
    """
    project: dict[str, Any] = {}
    name_list: list[list[Any]] = []
    with open(GPXfile, "rb") as handle:
        while True:
            try:
                data = pickle.load(handle)
            except EOFError:
                break
            datum = data[0]
            project[datum[0]] = {"data": datum[1]}
            name_list.append([datum[0]])
            for datus in data[1:]:
                project[datum[0]][datus[0]] = datus[1]
                name_list[-1].append(datus[0])
    return project, name_list


def get_gsas_inv_cov_matrix(
    cov_subset: np.ndarray,
    names_all: list[str],
    names_subset: list[str],
    I: np.ndarray,
    percentage_cutoff_inv_cov: float = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild full intensities and inverse covariance from a GSAS Pawley subset."""
    cov_subset = np.asarray(cov_subset, dtype=np.float64)
    intensities = np.asarray(I, dtype=np.float64)
    if cov_subset.ndim != 2 or cov_subset.shape[0] != cov_subset.shape[1]:
        raise ValueError("cov_subset must be square")
    if cov_subset.shape[0] != len(names_subset):
        raise ValueError("cov_subset size must match names_subset length")
    peak_indices = [i for i, name in enumerate(names_subset) if "PWLref" in name]
    names_all_pawley = [name for name in names_all if "PWL" in name]
    names_subset_pawley = [name for name in names_subset if "PWL" in name]
    missing_peaks = [
        name for name in names_all_pawley if name not in names_subset_pawley
    ]
    if len(names_all_pawley) != intensities.shape[0]:
        raise ValueError("Pawley reflection names and intensities have different sizes")
    inv_cov_subset = np.linalg.inv(cov_subset)
    inv_cov_subset = inv_cov_subset[peak_indices][:, peak_indices]
    inv_sigma_subset = np.sqrt(np.diag(inv_cov_subset))
    if np.any(inv_sigma_subset == 0.0):
        raise ValueError("inverse covariance diagonal contains zero")
    inv_cor_subset = (
        np.diag(1 / inv_sigma_subset) @ inv_cov_subset @ np.diag(1 / inv_sigma_subset)
    )
    inv_cor_full: list[Any] = []
    inv_sigma_full: list[Any] = []
    intensities_mod = np.copy(intensities)
    missing_count = 0
    for i, name in enumerate(names_all_pawley):
        if name not in missing_peaks:
            row_index = i - missing_count
            correlations = inv_cor_subset[row_index][row_index + 1 :]
            inv_cor_full.append(np.around(correlations, 2).tolist())
            inv_sigma_full.append(inv_sigma_subset[row_index])
        else:
            inv_sigma_full.append(None)
            inv_cor_full.append(None)
            missing_count += 1
    for i, value in enumerate(inv_sigma_full):
        if value is None:
            if i == 0:
                raise ValueError("first Pawley reflection cannot be missing")
            inv_sigma_full[i] = inv_sigma_full[i - 1]
    inv_sigma_mod = np.copy(inv_sigma_full)
    for i, correlation_row in enumerate(inv_cor_full):
        if correlation_row is None:
            continue
        k = 0
        if i < (len(inv_cor_full) - 1):
            while inv_cor_full[i + k + 1] is None:
                if i + k + 2 == len(inv_cor_full):
                    break
                k += 1
            if k > 0:
                base_correlations = inv_cor_full[i]
                for j in range(k + 1):
                    inv_cor_full[i + j] = (k - j) * [1.0] + base_correlations
                    intensities_mod[i + j] = intensities_mod[i + j] / (k + 1.0)
                    inv_sigma_mod[i + j] = inv_sigma_mod[i + j] * (k + 1.0)
    inv_cor_matrix = np.zeros((len(inv_cor_full), len(inv_cor_full)), dtype=np.float64)
    for i, correlation_row in enumerate(inv_cor_full):
        inv_cor_matrix[i, i] = 1.0
        if i == len(inv_cor_full) - 1:
            continue
        j = i + 1
        for corr in correlation_row or []:
            if j >= inv_cor_matrix.shape[0]:
                break
            if np.abs(corr) >= (percentage_cutoff_inv_cov / 100.0):
                inv_cor_matrix[i, j] = float(corr)
                inv_cor_matrix[j, i] = inv_cor_matrix[i, j]
            j += 1
    inverse_covariance_matrix = (
        np.diag(inv_sigma_mod) @ inv_cor_matrix @ np.diag(inv_sigma_mod)
    )
    return intensities_mod, inverse_covariance_matrix


def extract_gpx_profile(filename: str) -> dict[str, np.ndarray] | None:
    """Extract the observed/calculated powder profile stored in a trusted GSAS-II .gpx.

    GSAS-II stores histogram arrays as a 2-D array with columns for 2θ,
    observed intensity, weight/ESD helper, calculated intensity, background and
    observed-minus-calculated difference. Returns ``None`` when the project has
    no usable histogram profile.
    """
    with open(filename, "rb") as handle:
        while True:
            try:
                data = pickle.load(handle)
            except EOFError:
                return None
            head = data[0][0] if data and data[0] else None
            if isinstance(head, str) and head.startswith("PWDR "):
                entry = data[0][1] if len(data[0]) > 1 else None
                if not isinstance(entry, (list, tuple)):
                    return None
                fit_range = None
                for section in data[1:]:
                    if (
                        isinstance(section, (list, tuple))
                        and len(section) >= 2
                        and section[0] == "Limits"
                    ):
                        limits = section[1]
                        if isinstance(limits, (list, tuple)) and len(limits) >= 2:
                            candidate = limits[1]
                            if (
                                isinstance(candidate, (list, tuple))
                                and len(candidate) >= 2
                                and np.isfinite(float(candidate[0]))
                                and np.isfinite(float(candidate[1]))
                            ):
                                fit_range = (
                                    min(float(candidate[0]), float(candidate[1])),
                                    max(float(candidate[0]), float(candidate[1])),
                                )
                        if (
                            isinstance(limits, (list, tuple))
                            and len(limits) >= 1
                            and fit_range is None
                        ):
                            candidate = limits[0]
                            if (
                                isinstance(candidate, (list, tuple))
                                and len(candidate) >= 2
                                and np.isfinite(float(candidate[0]))
                                and np.isfinite(float(candidate[1]))
                            ):
                                fit_range = (
                                    min(float(candidate[0]), float(candidate[1])),
                                    max(float(candidate[0]), float(candidate[1])),
                                )
                        break
                raw = next(
                    (
                        item
                        for item in entry
                        if getattr(item, "ndim", None) == 2
                        and getattr(item, "shape", (0, 0))[1] >= 2
                    ),
                    None,
                )
                if raw is None:
                    return None
                arr = np.ma.filled(np.asarray(raw, dtype=float), np.nan)
                if arr.shape[0] > arr.shape[1]:
                    arr = arr.T
                if arr.shape[0] < 2 or arr.shape[1] < 2:
                    return None
                x = arr[0]
                observed = arr[1]
                valid = np.isfinite(x) & np.isfinite(observed)
                if fit_range is not None:
                    valid &= (x >= fit_range[0]) & (x <= fit_range[1])
                if not np.any(valid):
                    return None
                x = x[valid]
                order = np.argsort(x)
                x = x[order]
                observed = observed[order]
                calculated = arr[3][valid][order] if arr.shape[0] >= 4 else None
                background = arr[4][valid][order] if arr.shape[0] >= 5 else None
                sigma = np.sqrt(np.maximum(observed, 1.0))
                residual = None
                if calculated is not None:
                    residual = (observed - calculated) / sigma
                result: dict[str, np.ndarray] = {
                    "x": x,
                    "observed": observed,
                    "sigma": sigma,
                }
                if calculated is not None:
                    result["calculated"] = calculated
                if background is not None:
                    result["background"] = background
                if residual is not None:
                    result["residual"] = residual
                return result
