"""Input parsers, validated data models and the parser registry."""

from gallop.errors import UnknownSourceError
from gallop.io import dash, gsas, shelx, topas
from gallop.io.models import CrystalData, DataSource
from gallop.io.registry import (
    PARSERS,
    get_parser,
    parse_crystal_data,
    parse_source_name,
)

__all__ = [
    "CrystalData",
    "DataSource",
    "PARSERS",
    "UnknownSourceError",
    "dash",
    "get_parser",
    "gsas",
    "parse_crystal_data",
    "parse_source_name",
    "shelx",
    "topas",
]
