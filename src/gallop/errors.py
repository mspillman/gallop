"""Domain exception types shared across GALLOP packages."""

from __future__ import annotations


class GallopError(Exception):
    """Base class for GALLOP domain errors."""


class UnknownSourceError(GallopError, ValueError):
    """Raised when no parser is registered for a requested data source."""


class SGNotSupportedError(GallopError, ValueError):
    """Raised when a space-group operation is unsupported by the selected path."""


class FragmentGeometryError(GallopError, ValueError):
    """Raised when a fragment geometry or topology is invalid for the requested operation."""


class TopologyChangedError(GallopError, RuntimeError):
    """Raised when cached topology tensors no longer match the current input shapes."""
