"""CIF reading and writing contract tests using synthetic CIF fixtures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gallop import files
from gallop.structure import Structure


def test_cif_coordinate_reader_populates_structure(test_data_dir: Path) -> None:
    """CIF coordinate parsing stores full and no-H coordinates, species and default DW factors."""
    s = Structure(ignore_H_atoms=True)
    result = files.get_CIF_atomic_coords_and_species(
        s, str(test_data_dir / "cif" / "synthetic_famotidine.cif")
    )
    assert result is None
    assert s.cif_species == ["C", "S"]
    assert s.cif_frac_coords.shape == (2, 3)
    assert np.allclose(s.cif_frac_coords[0], [0.1, 0.2, 0.3])
    assert s.cif_species_no_H == ["C", "S"]
    assert s.cif_frac_coords_no_H.shape == (2, 3)
    assert s.CIF_dw_factors == {"C": 3.0, "S": 3.0}


def test_cif_reader_without_dw_factors_leaves_factor_request_unset(test_data_dir: Path) -> None:
    """Disabling CIF DW-factor extraction still fills coordinates and species."""
    s = Structure(ignore_H_atoms=False)
    files.get_CIF_atomic_coords_and_species(
        s, str(test_data_dir / "cif" / "synthetic_verap.cif"),
        add_CIF_dw_factors=False,
    )
    assert s.cif_species == ["C", "O"]
    assert s.cif_frac_coords.shape == (2, 3)
    assert not hasattr(s, "CIF_dw_factors")
