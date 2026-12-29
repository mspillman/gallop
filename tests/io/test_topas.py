"""TOPAS output parser tests using a minimal synthetic Pawley file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gallop.io import topas

TOPAS_TEXT = """la 1 lo 1.54056
a 5.0_
b 6.0_
c 7.0_
al 90.0_
be 90.0_
ga 90.0_
space_group "P 1 21/c 1"
gof 1.5
1 0 0 1 10.0 8.0 @ 100.0`_2.0
0 1 0 2 12.0 7.0 @ 200.0`_3.0
C_matrix
dummy
n 2
iprm 1 0.25 0.0
iprm 2 0.0 0.16
"""


def test_topas_matrix_parses_negative_values() -> None:
    """The covariance matrix parser reads floats, including adjacent negative tokens."""
    lines = [["iprm", "1", "0.5", "-1.5", "2.0"], ["iprm", "2", "0.25", "0.75", "0.0"]]
    matrix = topas.get_topas_matrix(lines)
    assert matrix.shape == (2, 3)
    assert matrix[0, 0] == 0.5
    assert matrix[0, 1] == -1.5
    assert matrix[0, 2] == 2.0
    assert matrix[1, 1] == 0.75


def test_topas_matrix_parses_concatenated_positive_and_negative_tokens() -> None:
    """Concatenated signed covariance values preserve positives and all negatives."""
    lines = [
        ["iprm", "1", "0.5-0.25-0.125"],
        ["iprm", "2", "-1.0-2.0-3.0"],
    ]
    matrix = topas.get_topas_matrix(lines)
    assert matrix.tolist() == [[0.5, -0.25, -0.125], [-1.0, -2.0, -3.0]]


def test_topas_output_loads_cell_reflections_and_inverse_covariance(
    tmp_path: Path,
) -> None:
    """A synthetic TOPAS output yields lattice, hkl, multiplicity-corrected intensities and inverse covariance."""
    path = tmp_path / "synthetic.out"
    path.write_text(TOPAS_TEXT)
    data = topas.TopasParser().parse(str(path))
    assert data.wavelength == 1.54056
    assert data.sg_number == 14
    assert data.hkl.tolist() == [[1, 0, 0], [0, 1, 0]]
    assert np.allclose(data.intensities, [100.0, 100.0])
    assert data.lattice.a == 5.0
    assert data.lattice.b == 6.0
    assert data.lattice.c == 7.0
    assert data.inverse_covariance_matrix.shape == (2, 2)
    assert np.allclose(np.diag(data.inverse_covariance_matrix), [4.0, 25.0])
    assert np.all(np.linalg.eigvals(data.inverse_covariance_matrix) > 0)


def test_topas_parser_rejects_missing_sections(tmp_path: Path) -> None:
    """Incomplete TOPAS output raises a ValueError naming the missing section."""
    path = tmp_path / "broken.out"
    path.write_text("la 1 lo 1.54056\n")
    with pytest.raises(ValueError, match="broken.out"):
        topas.TopasParser().parse(str(path))
