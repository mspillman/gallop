"""Structure container, data loading, prefix generation and restraint-indexing tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pymatgen.symmetry import groups

from gallop.structure import Structure


def _famotidine(data_dir: Path) -> Structure:
    """Create a Structure with the packaged Famotidine data and flexible fragment."""
    structure = Structure(name="Famotidine_crystal_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_structure_defaults_and_radiation_normalisation() -> None:
    """A fresh Structure initialises documented empty state and lower-cases radiation."""
    s = Structure(name="Example", radiation="Neutron")
    assert s.name == "Example"
    assert s.radiation == "neutron"
    assert s.ignore_H_atoms is True
    assert s.zmatrices == []
    assert s.distance_restraints == []
    assert s.distance_restraints_no_H == []
    assert s.angle_restraints == []
    assert s.torsion_restraints == []
    assert s.total_dof_calculated is False
    assert s.source is None
    assert repr(s) == "Example"


def test_dash_data_loading_and_resolution(data_dir: Path) -> None:
    """DASH loading populates hkl, lattice, space group, resolution and symmetry matrices."""
    s = _famotidine(data_dir)
    assert s.source == "dash"
    assert s.sg_number == 14
    assert s.centrosymmetric is True
    assert s.hkl.shape[0] == 228
    assert s.affine_matrices.shape == (4, 4, 4)
    assert s.lattice is not None
    assert s.dspacing.shape == s.hkl.shape[:1]
    assert s.data_resolution == pytest.approx(s.dspacing[-1])
    expected = s.wavelength / (2.0 * np.sin(np.deg2rad(s.twotheta / 2.0)))
    assert np.allclose(s.dspacing, np.around(expected, 3))
    bragg = s.wavelength / (2.0 * np.sin(np.deg2rad(10.0 / 2.0)))
    assert s.get_resolution(10.0, decimal_places=4) == pytest.approx(np.around(bragg, 4))


@pytest.mark.parametrize("sg", [1, 2, 3, 14, 19, 62, 88, 148, 167, 194, 225])
def test_centre_of_symmetry_matches_space_group_point_group(sg: int) -> None:
    """Centrosymmetry is true exactly for the Laue point groups."""
    s = Structure()
    s.space_group = groups.SpaceGroup.from_int_number(sg)
    expected = s.space_group.point_group in ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"]
    assert s.check_centre_of_symmetry() is expected
    matrices = s.get_affine_matrices()
    assert matrices.shape == (len(s.space_group.symmetry_ops), 4, 4)


def test_structure_dict_round_trip_and_derived_space_group(data_dir: Path) -> None:
    """Dict-mode JSON round-trip restores arrays, lattice, fragments and derived space group."""
    s = _famotidine(data_dir)
    restored = Structure()
    restored.from_json(s.to_json(return_json=False), is_json=False)
    assert restored.name == s.name
    assert restored.sg_number == s.sg_number
    assert restored.centrosymmetric == s.centrosymmetric
    assert restored.lattice == s.lattice
    assert np.array_equal(restored.hkl, s.hkl)
    assert len(restored.zmatrices) == 1
    assert restored.zmatrices[0].elements_no_H == s.zmatrices[0].elements_no_H
    assert np.array_equal(restored.zmatrices[0].coords_no_H, s.zmatrices[0].coords_no_H)
    assert restored.space_group == s.space_group


def test_expansion_prefix_and_degrees_of_freedom(data_dir: Path) -> None:
    """Coordinate expansion, intensity prefixes and degree-of-freedom totals match the loaded structure."""
    s = _famotidine(data_dir)
    coords, elements, n_h, occus, frac, just_asym = s.get_coords_occus_elements(False, False)
    assert coords.shape == (20, 3)
    assert len(elements) == 20
    assert occus.shape == (20,)
    assert just_asym is False
    n_h_expanded, species_occus = s.get_expanded(
        False, frac, elements, occus, n_h, False
    )[1:]
    assert len(species_occus) == 80
    assert n_h_expanded is not None
    assert len(n_h_expanded) == 80
    asym_prefix = s.generate_intensity_calculation_prefix(just_asymmetric=True)
    full_prefix = s.generate_intensity_calculation_prefix(just_asymmetric=False)
    assert asym_prefix.shape == (228, 20)
    assert full_prefix.shape == (228, 80)
    assert s.total_degrees_of_freedom == 14
    assert s.total_external_degrees_of_freedom == 7
    assert s.total_internal_degrees_of_freedom == 7
    assert s.zm_torsions.shape == (7,)
    assert s.total_dof_calculated is True


def test_add_restraint_uses_atom_names_and_no_h_indices(data_dir: Path) -> None:
    """The atom-name path appends distance/angle/torsion restraints in both full and no-H tables."""
    s = _famotidine(data_dir)
    s.add_restraint({"type": "distance", "atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5})
    assert len(s.distance_restraints) == 1
    assert len(s.distance_restraints_no_H) == 1
    assert s.distance_restraints[0][2] == pytest.approx(2.0)
    assert s.distance_restraints[0][3] == pytest.approx(0.5)
    s.add_restraint(
        {"type": "angle", "atom1": "S2", "atom2": "C3", "atom3": "C4", "atom4": "C2", "value": 109.5, "weight": 0.25}
    )
    assert len(s.angle_restraints) == 1
    assert len(s.angle_restraints_no_H) == 1
    s.add_restraint(
        {"type": "torsion", "atom1": "S2", "atom2": "C3", "atom3": "C4", "atom4": "C2", "value": 180.0, "weight": 0.1}
    )
    assert len(s.torsion_restraints) == 1
    assert len(s.torsion_restraints_no_H) == 1


def test_add_restraint_rejects_missing_type_or_value(data_dir: Path) -> None:
    """Restraints without a recognised type or value fail with a clear assertion."""
    s = _famotidine(data_dir)
    with pytest.raises(AssertionError, match="restraint type"):
        s.add_restraint({"atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5})
    with pytest.raises(AssertionError, match="restraint value"):
        s.add_restraint({"type": "distance", "atom1": "S2", "atom2": "C3", "weight": 0.5})
