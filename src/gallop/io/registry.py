"""Registry mapping input source names to validated CrystalData parsers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from gallop.errors import UnknownSourceError
from gallop.io import dash, gsas, shelx, topas
from gallop.io.models import CrystalData, DataSource


class Parser(Protocol):
    """Protocol implemented by input-format parsers returning validated CrystalData."""

    @property
    def source(self) -> DataSource:
        """Return the data source handled by this parser."""
        ...

    def parse(
        self,
        filename: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> CrystalData:
        """Parse one input file into validated CrystalData."""
        ...


def _optional_array(raw: Mapping[str, Any], key: str, dtype: Any) -> Any:
    """Return a converted optional numpy array from a raw parser mapping."""
    value = raw.get(key)
    if value is None:
        return None
    return np.asarray(value, dtype=dtype)


def _crystal_data_from_raw(raw: Mapping[str, Any], source: DataSource) -> CrystalData:
    """Convert a legacy parser dictionary into a validated CrystalData record."""
    hkl = np.asarray(raw["hkl"], dtype=np.int64)
    intensities = np.asarray(raw["intensities"], dtype=np.float64)
    inverse = np.asarray(raw["inverse_covariance_matrix"], dtype=np.float64)
    if source is DataSource.DASH:
        raw_chi = raw.get("PawleyChiSq")
        try:
            pawley_chi_sq = float(raw_chi) if raw_chi is not None else None
        except (TypeError, ValueError):
            pawley_chi_sq = None
        twotheta = np.asarray(raw["twotheta"], dtype=np.float64)
        dspacing = None
        profile = _optional_array(raw, "profile", np.float64)
        baseline = _optional_array(raw, "baseline_peaks", np.float64)
        contributing = _optional_array(raw, "n_contributing_peaks", np.float64)
        sigma = _optional_array(raw, "sigma", np.float64)
        wavelength = raw.get("wavelength")
        wavelength = None if wavelength is None else float(wavelength)
        sg_setting = raw.get("sg_setting")
        original_sg_number = raw.get("original_sg_number")
        unit_cell = _optional_array(raw, "unit_cell", np.float64)
        single_crystal = str(raw_chi).lower() == "single crystal"
    elif source is DataSource.TOPAS:
        twotheta = np.asarray(raw["twotheta"], dtype=np.float64)
        dspacing = None
        profile = None
        baseline = None
        contributing = None
        sigma = None
        wavelength = raw.get("wavelength")
        wavelength = None if wavelength is None else float(wavelength)
        pawley_chi_sq = None
        sg_setting = None
        original_sg_number = raw.get("original_sg_number")
        unit_cell = None
        single_crystal = False
    else:
        twotheta = None
        dspacing = np.asarray(raw["dspacing"], dtype=np.float64)
        profile = None
        baseline = None
        contributing = None
        sigma = _optional_array(raw, "sigma", np.float64)
        wavelength = raw.get("wavelength")
        wavelength = None if wavelength is None else float(wavelength)
        pawley_chi_sq = None
        sg_setting = None
        original_sg_number = raw.get("original_sg_number")
        unit_cell = None
        single_crystal = False
    return CrystalData(
        hkl=hkl,
        intensities=intensities,
        inverse_covariance_matrix=inverse,
        lattice=raw["lattice"],
        space_group=raw["space_group"],
        sg_number=int(raw["sg_number"]),
        source=source,
        wavelength=wavelength,
        twotheta=twotheta,
        dspacing=dspacing,
        sigma=sigma,
        profile=profile,
        baseline_peaks=baseline,
        n_contributing_peaks=contributing,
        pawley_chi_sq=pawley_chi_sq,
        sg_setting=sg_setting,
        original_sg_number=(
            int(original_sg_number) if original_sg_number is not None else None
        ),
        unit_cell=unit_cell,
        single_crystal=single_crystal,
    )


@dataclass(frozen=True, slots=True)
class _SourceParser:
    """Parser wrapper around one module-level loader function."""

    source: DataSource
    module: Any
    function_name: str
    accepts_hklfile: bool = False

    def parse(
        self,
        filename: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> CrystalData:
        """Invoke the loader and validate its output through CrystalData."""
        loader = getattr(self.module, self.function_name)
        if self.accepts_hklfile:
            raw = loader(filename, hklfile)
        else:
            raw = loader(filename, percentage_cutoff_inv_cov=percentage_cutoff)
        return _crystal_data_from_raw(raw, self.source)


PARSERS: Mapping[DataSource, Parser] = {
    DataSource.DASH: _SourceParser(DataSource.DASH, dash, "get_data_from_DASH_sdi"),
    DataSource.GSAS: _SourceParser(DataSource.GSAS, gsas, "get_data_from_GSAS_gpx"),
    DataSource.TOPAS: _SourceParser(
        DataSource.TOPAS, topas, "get_data_from_TOPAS_output"
    ),
    DataSource.SHELX: _SourceParser(
        DataSource.SHELX, shelx, "get_shelx_data", accepts_hklfile=True
    ),
}


def parse_source_name(source: str) -> DataSource:
    """Resolve a user source label to a DataSource enum value."""
    folded = source.strip().lower()
    aliases = {
        "dash": DataSource.DASH,
        "gsas": DataSource.GSAS,
        "gsas-ii": DataSource.GSAS,
        "gsas ii": DataSource.GSAS,
        "topas": DataSource.TOPAS,
        "shelx": DataSource.SHELX,
    }
    try:
        return aliases[folded]
    except KeyError as exc:
        supported = ", ".join(item.value for item in DataSource)
        raise UnknownSourceError(
            f"unknown data source {source!r}; choose one of: {supported}"
        ) from exc


def get_parser(source: str) -> Parser:
    """Return the registered parser for a source label or raise UnknownSourceError."""
    return PARSERS[parse_source_name(source)]


def parse_crystal_data(
    filename: str,
    source: str,
    *,
    hklfile: str | None = None,
    percentage_cutoff: float = 20.0,
) -> CrystalData:
    """Parse one file through the registered parser for its source."""
    return get_parser(source).parse(
        filename, hklfile=hklfile, percentage_cutoff=percentage_cutoff
    )
