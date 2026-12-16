"""Registry mapping input source names to validated PXRD data parsers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from gallop.errors import UnknownSourceError
from gallop.io.dash import DashParser
from gallop.io.gsas import GsasParser
from gallop.io.models import DataSource, PxrdData
from gallop.io.shelx import ShelxParser
from gallop.io.topas import TopasParser


class Parser(Protocol):
    """Protocol implemented by input-format parsers returning validated PXRD data."""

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
    ) -> PxrdData:
        """Parse one input file into validated PXRD data."""
        ...


PARSERS: Mapping[DataSource, Parser] = {
    DataSource.DASH: DashParser(),
    DataSource.GSAS: GsasParser(),
    DataSource.TOPAS: TopasParser(),
    DataSource.SHELX: ShelxParser(),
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


def parse_pxrd_data(
    filename: str,
    source: str,
    *,
    hklfile: str | None = None,
    percentage_cutoff: float = 20.0,
) -> PxrdData:
    """Parse one file through the registered parser for its source."""
    return get_parser(source).parse(
        filename, hklfile=hklfile, percentage_cutoff=percentage_cutoff
    )
