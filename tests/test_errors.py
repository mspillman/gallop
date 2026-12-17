"""Domain exception taxonomy contracts."""

from __future__ import annotations

import pytest

from gallop.errors import GallopError, UnknownSourceError


def test_unknown_source_error_is_a_gallop_error_and_value_error() -> None:
    """UnknownSourceError is a GallopError and ValueError carrying a message."""
    assert issubclass(UnknownSourceError, GallopError)
    assert issubclass(UnknownSourceError, ValueError)
    with pytest.raises(GallopError, match="unknown source"):
        raise UnknownSourceError("unknown source")
