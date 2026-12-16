"""Z-matrix IO reader and fragment-conversion tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gallop.io.zmatrix import (
    add_zmatrix,
    fragment_from_zmatrix,
    load_zmatrix_data,
    read_dash_zmatrix,
    read_fragment,
    read_gaussian_zmatrix,
)
from gallop.core.crystal import Crystal


def test_dash_zmatrix_data_record_validates_and_converts(data_dir: Path) -> None:
    """The DASH reader returns validated ZMatrixData that converts into an equivalent fragment."""
    data = read_dash_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"))
    assert len(data.elements) == 35
    assert data.coords.shape == (35, 3)
    assert data.atom_names[0] == "S2"
    fragment = fragment_from_zmatrix(data, filename="FOGVIG03_1.zmatrix")
    assert fragment.degrees_of_freedom == 14
    assert fragment.elements_no_H[:4] == ["S", "C", "C", "C"]
    assert np.array_equal(fragment.coords, data.coords)


def test_gaussian_zmatrix_reader_supports_padding_and_variables(
    tmp_path: Path,
) -> None:
    """A synthetic Gaussian Z-matrix with variables parses into a valid fragment."""
    path = tmp_path / "gaussian.zmatrix"
    path.write_text(
        "Z-Matrix:\nC 0 0.0 0 0.0 0 0.0\nC 1 R1 1 0.0 0 0.0\nVariables:\nR1 1.5\n"
    )
    data = read_gaussian_zmatrix(str(path))
    assert data.elements == ("C", "C")
    assert data.coords[1, 0] == pytest.approx(1.5)
    fragment = read_fragment(str(path), zmformat="gaussian")
    assert len(fragment.elements) == 2
    assert len(fragment.atom_names) == 2


def test_zmatrix_reader_rejects_malformed_rows_and_formats(tmp_path: Path) -> None:
    """Malformed Z-matrix files and unsupported formats raise clear ValueErrors."""
    broken = tmp_path / "broken.zmatrix"
    broken.write_text("header\n1 1 1 90 90 90\n1 0\nC 1.0 0\n")
    with pytest.raises(ValueError, match="broken.zmatrix:4"):
        read_dash_zmatrix(str(broken))
    with pytest.raises(ValueError, match="unsupported Z-matrix format"):
        load_zmatrix_data(str(broken), zmformat="unknown")


def test_add_zmatrix_appends_converted_fragment_without_crystal_method(
    data_dir: Path,
) -> None:
    """The IO boundary adds Z-matrices to a Crystal and Crystal no longer reads files."""
    structure = Crystal(name="zm_io", ignore_H_atoms=True)
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    assert len(structure.zmatrices) == 1
    assert not hasattr(structure, "add_zmatrix")


def test_gaussian_reader_handles_spaced_variables_and_reports_source_lines(
    tmp_path: Path,
) -> None:
    """Spaced variable assignments parse and malformed rows report their source line."""
    valid = tmp_path / "spaced.zmatrix"
    valid.write_text(
        "Z-Matrix:\nC 0 0.0 0 0.0 0 0.0\nC 1 R1 1 0.0 0 0.0\nVariables:\nR1 = 1.5\n",
        encoding="utf-8",
    )
    data = read_gaussian_zmatrix(str(valid))
    assert data.coords[1, 0] == pytest.approx(1.5)

    broken = tmp_path / "line.zmatrix"
    broken.write_text(
        "Z-Matrix:\n\nC 0 0.0 0 0.0 0 0.0\nC 1 not-a-number 1 0.0 0 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="line.zmatrix:4"):
        read_gaussian_zmatrix(str(broken))
