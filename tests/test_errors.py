"""Domain exception taxonomy contracts."""

from __future__ import annotations

import pytest

from gallop.errors import (
    FragmentGeometryError,
    GallopError,
    SGNotSupportedError,
    TopologyChangedError,
    UnknownSourceError,
)


def test_domain_errors_share_base_and_carry_documented_base_classes() -> None:
    """Each domain error is a GallopError and maintains its public base exception type."""
    for error in (
        UnknownSourceError,
        SGNotSupportedError,
        FragmentGeometryError,
        TopologyChangedError,
    ):
        assert issubclass(error, GallopError)
        with pytest.raises(GallopError):
            raise error("domain failure")
    assert issubclass(UnknownSourceError, ValueError)
    assert issubclass(SGNotSupportedError, ValueError)
    assert issubclass(FragmentGeometryError, ValueError)
    assert issubclass(TopologyChangedError, RuntimeError)
