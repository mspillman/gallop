"""Domain exception types shared across GALLOP packages."""

from __future__ import annotations


class GallopError(Exception):
    """Base class for GALLOP domain errors."""


class UnknownSourceError(GallopError, ValueError):
    """Raised when no parser is registered for a requested data source."""


class SGNotSupportedError(GallopError, ValueError):
    """Reserved domain error for unsupported space-group operations."""


class FragmentGeometryError(GallopError, ValueError):
    """Reserved domain error for invalid fragment geometry or topology."""


class TopologyChangedError(GallopError, RuntimeError):
    """Reserved domain error for cached topology tensor mismatch."""
