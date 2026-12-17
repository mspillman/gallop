"""Structure plotting CIF filtering tests."""

from __future__ import annotations

import gemmi
import pytest

pytest.importorskip("streamlit")

from gallop.app.streamlit import plots  # noqa: E402


pytestmark = pytest.mark.ui

CIF_TEXT = (
    "data_structure\n"
    "_cell_length_a 5.0\n"
    "_diffrn_radiation_wavelength 1.5418\n"
    "loop_\n"
    "_atom_site_type_symbol\n"
    "_atom_site_label\n"
    "_atom_site_fract_x\n"
    "_atom_site_fract_y\n"
    "_atom_site_fract_z\n"
    "C C1 0.1 0.2 0.3\n"
    "\n"
    "   \n"
    "H H1 0.4 0.5 0.6\n"
    "O O1 0.7 0.8 0.9\n"
)

REORDERED_ATOM_SITE_CIF_TEXT = (
    "data_structure\n"
    "loop_\n"
    "_atom_site_label\n"
    "_atom_site_fract_x\n"
    "_atom_site_type_symbol\n"
    "C1 0.1 C\n"
    "H1 0.4 H\n"
    "O1 0.7 O\n"
)

ONLY_HYDROGEN_ATOM_SITE_CIF_TEXT = (
    "data_structure\n"
    "_cell_length_a 5.0\n"
    "loop_\n"
    "_atom_site_type_symbol\n"
    "_atom_site_label\n"
    "_atom_site_fract_x\n"
    "_atom_site_fract_y\n"
    "_atom_site_fract_z\n"
    "H H1 0.4 0.5 0.6\n"
    "H H2 0.1 0.2 0.3\n"
)


def test_filter_structure_cif_handles_blank_and_non_atom_records() -> None:
    """Blank lines and non-atom records do not break hydrogen filtering."""
    filtered = plots.filter_structure_cif(CIF_TEXT, hide_H=True)
    document = gemmi.cif.read_string(filtered)
    block = document.sole_block()
    site_types = [
        gemmi.cif.as_string(value).strip()
        for value in block.find_values("_atom_site_type_symbol")
    ]
    assert site_types == ["C", "O"]
    assert block.find_pair_item("_diffrn_radiation_wavelength") is not None
    assert block.find_pair_item("_cell_length_a") is not None


def test_filter_structure_cif_keeps_hydrogens_when_hiding_is_disabled() -> None:
    """Disabling hydrogen hiding returns the CIF text unchanged."""
    assert plots.filter_structure_cif(CIF_TEXT, hide_H=False) == CIF_TEXT


def test_filter_structure_cif_handles_cif_without_atom_sites() -> None:
    """A CIF without an atom-site loop is returned without modification errors."""
    text = "data_structure\n_cell_length_a 5.0\n\n   \n"
    filtered = plots.filter_structure_cif(text, hide_H=True)
    block = gemmi.cif.read_string(filtered).sole_block()
    assert block.find_pair_item("_cell_length_a") is not None


def test_filter_structure_cif_uses_type_symbol_column_index() -> None:
    """Hydrogen filtering reads the type-symbol column when it is not first."""
    filtered = plots.filter_structure_cif(REORDERED_ATOM_SITE_CIF_TEXT, hide_H=True)
    block = gemmi.cif.read_string(filtered).sole_block()
    labels = [
        gemmi.cif.as_string(value).strip()
        for value in block.find_values("_atom_site_label")
    ]
    site_types = [
        gemmi.cif.as_string(value).strip()
        for value in block.find_values("_atom_site_type_symbol")
    ]
    assert labels == ["C1", "O1"]
    assert site_types == ["C", "O"]


def test_filter_structure_cif_handles_loop_with_only_hydrogen_rows() -> None:
    """An atom-site loop containing only hydrogens yields no remaining sites."""
    filtered = plots.filter_structure_cif(ONLY_HYDROGEN_ATOM_SITE_CIF_TEXT, hide_H=True)
    block = gemmi.cif.read_string(filtered).sole_block()
    assert list(block.find_values("_atom_site_type_symbol")) == []
    assert block.find_pair_item("_cell_length_a") is not None
