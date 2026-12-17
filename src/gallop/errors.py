"""Domain exception types shared across GALLOP packages."""

from __future__ import annotations


class GallopError(Exception):
    """Base class for GALLOP domain errors."""


class UnknownSourceError(GallopError, ValueError):
    """Raised when no parser is registered for a requested data source."""
