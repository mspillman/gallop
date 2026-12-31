"""Z-matrix IO reader and fragment-conversion tests."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from gallop.core.crystal import Crystal
from gallop.io.models import ZMatrixData
from gallop.io.zmatrix import (
    add_zmatrix,
    fragment_from_zmatrix,
    load_zmatrix_data,
    read_dash_zmatrix,
    read_fragment,
    read_gaussian_zmatrix,
    rewrite_dash_zmatrix_torsion_flag,
    ring_opening_torsion,
    unique_dash_zmatrix_labels,
)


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


def test_gaussian_zmatrix_reader_parses_full_rows_with_variables(
    tmp_path: Path,
) -> None:
    """A synthetic Gaussian Z-matrix with variables in full rows parses into a valid fragment."""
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


def test_gaussian_zmatrix_substitutes_variables_in_all_value_fields(
    tmp_path: Path,
) -> None:
    """Variable names resolve in bond length, angle and torsion positions with zero refinable flags."""
    path = tmp_path / "variables.zmatrix"
    path.write_text(
        "Z-Matrix:\nC\nC 1 R1 1 A1 0 T1\nVariables:\nR1 = 1.5\nA1 109.5\nT1 30.0\n",
        encoding="utf-8",
    )
    data = read_gaussian_zmatrix(str(path))
    assert data.elements == ("C", "C")
    assert data.coords.tolist() == [[0.0, 0.0, 0.0], [1.5, 109.5, 30.0]]
    assert data.bond_connection.tolist() == [0, 1]
    assert data.angle_connection.tolist() == [0, 1]
    assert data.torsion_connection.tolist() == [0, 0]
    assert data.bond_refinable.tolist() == [0, 0]
    assert data.angle_refinable.tolist() == [0, 0]
    assert data.torsion_refinable.tolist() == [0, 0]


@pytest.mark.parametrize(
    ("line", "connections", "values"),
    [
        ("C", (0, 0, 0), (0.0, 0.0, 0.0)),
        ("C 1", (1, 0, 0), (0.0, 0.0, 0.0)),
        ("C 1 1.5", (1, 0, 0), (1.5, 0.0, 0.0)),
        ("C 1 1.5 2", (1, 2, 0), (1.5, 0.0, 0.0)),
        ("C 1 1.5 2 109.5", (1, 2, 0), (1.5, 109.5, 0.0)),
        ("C 1 1.5 2 109.5 3", (1, 2, 3), (1.5, 109.5, 0.0)),
    ],
    ids=[
        "one-field",
        "two-fields",
        "three-fields",
        "four-fields",
        "five-fields",
        "six-fields",
    ],
)
def test_gaussian_zmatrix_short_rows_pad_by_field_type(
    tmp_path: Path,
    line: str,
    connections: tuple[int, int, int],
    values: tuple[float, float, float],
) -> None:
    """Short Gaussian rows zero-pad integer connection fields and float value fields by position."""
    path = tmp_path / "short.zmatrix"
    path.write_text(f"Z-Matrix:\n{line}\n", encoding="utf-8")
    data = read_gaussian_zmatrix(str(path))
    assert data.elements == ("C",)
    assert data.bond_connection.tolist() == [connections[0]]
    assert data.angle_connection.tolist() == [connections[1]]
    assert data.torsion_connection.tolist() == [connections[2]]
    assert data.coords.tolist() == [list(values)]
    assert data.bond_refinable.tolist() == [0]
    assert data.angle_refinable.tolist() == [0]
    assert data.torsion_refinable.tolist() == [0]
    assert data.occus.tolist() == [1.0]
    assert data.atom_names == ("C1",)
    assert data.dw_factors == {}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "contains no atoms"),
        ("Z-Matrix:\nVariables:\nR1 1.5\n", "contains no atoms"),
        ("C\nVariables:\nR1 =\n", "malformed.zmatrix:3: malformed variable definition"),
        ("C\nVariables:\nR1\n", "malformed.zmatrix:3: malformed variable definition"),
        (
            "C\nVariables:\n= 1.5\n",
            "malformed.zmatrix:3: malformed variable definition",
        ),
        ("C\nVariables:\nR1 nan\n", "malformed.zmatrix:3: non-finite variable value"),
        ("C 0 nan 0 90 0 0\n", "malformed.zmatrix:1: non-finite bond length value"),
        ("C 0 R1 0 90 0 0\n", "malformed.zmatrix:1: invalid bond length value"),
        ("C 1.5 1.0 0 90 0 0\n", "malformed.zmatrix:1: invalid bond connection value"),
    ],
    ids=[
        "empty",
        "variables-only",
        "variable-missing-value",
        "variable-missing-value-without-equals",
        "variable-missing-name",
        "non-finite-variable",
        "non-finite-bond-length",
        "unknown-variable-token",
        "non-integer-connection",
    ],
)
def test_gaussian_zmatrix_parser_rejects_malformed_inputs(
    tmp_path: Path, text: str, match: str
) -> None:
    """Malformed Gaussian Z-matrices raise ValueErrors with source file and line context."""
    path = tmp_path / "malformed.zmatrix"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_gaussian_zmatrix(str(path))


@pytest.mark.parametrize(
    ("line", "missing"),
    [
        ("C", "bond, angle, torsion"),
        ("C 3 1.5", "angle, torsion"),
        ("C 3 1.5 2", "torsion"),
        ("C 3 1.5 2 109.5", "torsion"),
    ],
    ids=["element-only", "no-angle-or-torsion", "no-torsion", "no-torsion-value"],
)
def test_gaussian_zmatrix_rejects_short_fourth_atom_row(
    tmp_path: Path, line: str, missing: str
) -> None:
    """A fourth-or-later atom missing connection fields is rejected instead of aliasing an atom."""
    path = tmp_path / "short_fourth_atom.zmatrix"
    path.write_text(
        "Z-Matrix:\n"
        "C 0 0.0 0 0.0 0 0.0\n"
        "C 1 1.5 1 90.0 0 0.0\n"
        "C 2 1.5 2 90.0 1 90.0\n"
        f"{line}\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"short_fourth_atom.zmatrix:5: Gaussian Z-matrix atom 4 is missing "
            f"connection fields: {missing}"
        ),
    ):
        read_gaussian_zmatrix(str(path))


def test_gaussian_zmatrix_full_fourth_atom_row_converts_without_aliasing(
    tmp_path: Path,
) -> None:
    """A full-length fourth atom row converts using its explicit connection indices."""
    path = tmp_path / "full_fourth_atom.zmatrix"
    path.write_text(
        "Z-Matrix:\n"
        "C 0 0.0 0 0.0 0 0.0\n"
        "C 1 1.5 1 90.0 0 0.0\n"
        "C 2 1.5 2 90.0 1 90.0\n"
        "C 3 1.5 2 109.5 1 180.0\n",
        encoding="utf-8",
    )
    fragment = read_fragment(str(path), zmformat="gaussian")
    assert fragment.bond_connection.tolist() == [-1, 0, 1, 2]
    assert fragment.angle_connection.tolist() == [-1, 0, 1, 1]
    assert fragment.torsion_connection.tolist() == [-1, -1, 0, 0]
    assert fragment.initial_cartesian.shape == (4, 3)
    assert np.isfinite(fragment.initial_cartesian).all()


def _zmatrix_payload(**overrides: object) -> dict[str, object]:
    """Return a valid four-atom Z-matrix payload with overrides for validation tests."""
    payload: dict[str, object] = {
        "elements": ("C", "C", "C", "C"),
        "coords": np.array(
            [[0.0, 0.0, 0.0], [1.5, 90.0, 0.0], [1.5, 90.0, 0.0], [1.5, 109.5, 180.0]],
            dtype=np.float64,
        ),
        "bond_connection": np.array([0, 1, 2, 3], dtype=np.int64),
        "angle_connection": np.array([0, 0, 1, 2], dtype=np.int64),
        "torsion_connection": np.array([0, 0, 0, 1], dtype=np.int64),
        "bond_refinable": np.zeros(4, dtype=np.int64),
        "angle_refinable": np.zeros(4, dtype=np.int64),
        "torsion_refinable": np.zeros(4, dtype=np.int64),
        "occus": np.ones(4, dtype=np.float64),
        "atom_names": ("C1", "C2", "C3", "C4"),
        "dw_factors": {},
    }
    payload.update(overrides)
    return payload


def test_zmatrix_data_rejects_self_and_future_connections() -> None:
    """Fourth-or-later atoms may only reference earlier atoms, never self or future rows."""
    with pytest.raises(ValueError, match="expected an earlier atom"):
        fragment_from_zmatrix(
            ZMatrixData(**_zmatrix_payload(bond_connection=np.array([0, 1, 2, 4])))
        )
    with pytest.raises(ValueError, match="invalid angle_connection 5"):
        fragment_from_zmatrix(
            ZMatrixData(**_zmatrix_payload(angle_connection=np.array([0, 0, 1, 5])))
        )


def test_zmatrix_data_rejects_out_of_range_or_self_connections() -> None:
    """Connection indices must reference earlier one-based atoms and stay in bounds."""
    with pytest.raises(ValueError, match="atom index"):
        fragment_from_zmatrix(
            ZMatrixData(**_zmatrix_payload(bond_connection=np.array([0, 1, 2, 99])))
        )
    with pytest.raises(ValueError, match="expected an earlier atom"):
        fragment_from_zmatrix(
            ZMatrixData(**_zmatrix_payload(torsion_connection=np.array([0, 0, 0, 0])))
        )
    with pytest.raises(ValueError, match="atom index"):
        fragment_from_zmatrix(
            ZMatrixData(**_zmatrix_payload(angle_connection=np.array([0, 0, 1, -1])))
        )


def test_ring_opening_torsion_and_flag_rewrite_open_famotidine_ring() -> None:
    """Opening the inferred thiazole ring bond marks a non-hydrogen ring torsion refinable."""
    path = (
        Path(__file__).resolve().parents[2]
        / "src/gallop/example_data/FOGVIG03_1.zmatrix"
    )
    data = read_dash_zmatrix(str(path))
    row, torsion_atoms = ring_opening_torsion(data, 16, 17)
    assert row == 16
    assert torsion_atoms[3] == 16
    text = path.read_text(encoding="utf-8")
    updated = rewrite_dash_zmatrix_torsion_flag(text, row, flag=1)
    lines = updated.splitlines()
    rewritten_row = lines[3 + row].split()
    original_row = text.splitlines()[3 + row].split()
    assert rewritten_row[6] == "1"
    assert rewritten_row[:6] == original_row[:6]
    assert rewritten_row[7:] == original_row[7:]


def test_ring_opening_torsion_rejects_non_ring_bond() -> None:
    """An explicit tree bond or invalid atom index cannot be opened as a ring closure."""
    path = (
        Path(__file__).resolve().parents[2]
        / "src/gallop/example_data/FOGVIG03_1.zmatrix"
    )
    data = read_dash_zmatrix(str(path))
    with pytest.raises(ValueError, match="already joined"):
        ring_opening_torsion(data, 0, 1)
    with pytest.raises(ValueError, match="distinct valid atom indices"):
        ring_opening_torsion(data, 0, 0)


def test_unique_dash_zmatrix_labels_rewrites_collisions_and_linked_labels() -> None:
    """Duplicate atom labels and linked-label columns are auto-renamed deterministically."""
    text = """header
1 1 1 90 90 90
4 0
C 1.5 0 0 0 0 0 0 0 0 3.0 1.0 1 C1
C 1.5 0 0 0 0 0 1 0 0 3.0 1.0 2 C1 C1
C 1.5 0 0 0 0 0 2 1 0 3.0 1.0 3 C2 C1 C1
C 1.5 0 0 0 0 0 3 2 1 3.0 1.0 4 C2 C2 C1 C1
"""
    updated, renamed = unique_dash_zmatrix_labels(text, {"C1"})
    assert renamed == [
        ("C1", "C1_2"),
        ("C1", "C1_3"),
        ("C2", "C2_2"),
    ]
    rows = [line.split() for line in updated.splitlines()[3:]]
    assert [row[13] for row in rows] == ["C1_2", "C1_3", "C2", "C2_2"]
    # Linked labels are updated from the connection indices rather than text substitution.
    assert rows[1][14] == "C1_2"
    assert rows[2][14:16] == ["C1_3", "C1_2"]
    assert rows[3][14:17] == ["C2", "C1_3", "C1_2"]
    unchanged, no_renames = unique_dash_zmatrix_labels(updated, set())
    assert unchanged == updated
    assert no_renames == []
