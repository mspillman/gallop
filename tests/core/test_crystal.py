"""Crystal container, data loading, prefix generation and restraint-indexing tests."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from pymatgen.core import Lattice
from pymatgen.core import Structure as PmgStructure

import gallop
from gallop.core import chisqd_inputs, scattering
from gallop.core.crystal import Crystal
from gallop.core.space_group import resolve_space_group
from gallop.io.models import DataSource, PxrdData
from gallop.io.zmatrix import add_zmatrix


def _famotidine(data_dir: Path) -> Crystal:
    """Create a Crystal with the packaged Famotidine data and flexible fragment."""
    structure = Crystal(name="Famotidine_crystal_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_add_restraint_rejects_non_finite_values_and_non_positive_weights(
    data_dir: Path,
) -> None:
    """Direct add_restraint validates finite values and strictly positive weights."""
    structure = _famotidine(data_dir)
    for value, weight, match in (
        (float("nan"), 1.0, "finite"),
        (float("inf"), 1.0, "finite"),
        (2.0, 0.0, "greater than zero"),
        (2.0, -1.0, "greater than zero"),
    ):
        with pytest.raises(ValueError, match=match):
            structure.add_restraint(
                {
                    "type": "distance",
                    "atom1": "N1",
                    "atom2": "C1",
                    "value": value,
                    "weight": weight,
                }
            )


def test_structure_defaults_and_radiation_normalisation() -> None:
    """A fresh Crystal initialises documented empty state and lower-cases radiation."""
    s = Crystal(name="Example", radiation="Neutron")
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
    assert s.get_resolution(10.0, decimal_places=4) == pytest.approx(
        np.around(bragg, 4)
    )


@pytest.mark.parametrize("sg", [1, 2, 3, 14, 19, 62, 88, 148, 167, 194, 225])
def test_centre_of_symmetry_matches_space_group_point_group(sg: int) -> None:
    """Centrosymmetry is true exactly for the Laue point groups."""
    s = Crystal()
    s.space_group = resolve_space_group(it_number=sg)
    expected = s.space_group.point_group in [
        "-1",
        "2/m",
        "mmm",
        "4/m",
        "4/mmm",
        "-3",
        "-3m",
        "6/m",
        "6/mmm",
        "m-3",
        "m-3m",
    ]
    assert s.check_centre_of_symmetry() is expected
    matrices = s.get_affine_matrices()
    assert matrices.shape == (len(s.space_group.symmetry_ops), 4, 4)


def test_structure_dict_round_trip_and_derived_space_group(data_dir: Path) -> None:
    """Dict-mode JSON round-trip restores arrays, lattice, fragments and derived space group."""
    s = _famotidine(data_dir)
    restored = Crystal()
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


def test_crystal_json_omits_profile_tensor_cache_and_round_trips(
    data_dir: Path,
) -> None:
    """A populated profile tensor cache is not serialized by Crystal.to_json."""
    structure = _famotidine(data_dir)
    chisqd_inputs.get_profile_tensors(structure, 1, torch.float32, torch.device("cpu"))
    assert "_profile_tensor_cache" in structure.__dict__
    dump = structure.to_json(return_json=False)
    assert isinstance(dump, dict)
    assert all(not key.startswith("_") for key in dump)
    assert "_profile_tensor_cache" not in dump
    restored = Crystal()
    restored.from_json(dump, is_json=False)
    assert restored.name == structure.name
    assert restored.sg_number == structure.sg_number
    assert restored.lattice == structure.lattice
    assert np.array_equal(restored.hkl, structure.hkl)
    assert np.array_equal(restored.profile, structure.profile)
    assert np.array_equal(restored.baseline_peaks, structure.baseline_peaks)
    assert np.array_equal(restored.n_contributing_peaks, structure.n_contributing_peaks)


def test_crystal_json_string_omits_profile_tensor_cache() -> None:
    """JSON string serialization ignores private transient profile cache state."""
    structure = Crystal(name="Profile_cache_only")
    structure.lattice = Lattice.cubic(10.0)
    structure.space_group = resolve_space_group(it_number=1)
    structure.profile = np.zeros((2, 3), dtype=np.float64)
    structure._profile_tensor_cache = {
        "key": ({"tensor": torch.ones(2)}, structure.profile, structure.profile)
    }
    payload = structure.to_json(return_json=True)
    assert isinstance(payload, str)
    parsed = json.loads(payload)
    assert "_profile_tensor_cache" not in parsed
    restored = Crystal()
    restored.from_json(payload, is_json=True)
    assert restored.name == structure.name
    assert restored.lattice == structure.lattice
    assert np.array_equal(restored.profile, structure.profile)


def test_crystal_json_string_round_trip_serialises_numpy_integer_counts(
    data_dir: Path,
) -> None:
    """JSON string mode converts NumPy integer DoF totals and restores the full structure."""
    structure = _famotidine(data_dir)
    assert isinstance(structure.total_degrees_of_freedom, np.integer)
    assert isinstance(structure.total_internal_degrees_of_freedom, np.integer)
    payload = structure.to_json(return_json=True)
    assert isinstance(payload, str)
    parsed = json.loads(payload)
    assert isinstance(parsed["total_degrees_of_freedom"][0], int)
    assert isinstance(parsed["total_internal_degrees_of_freedom"][0], int)
    restored = Crystal()
    restored.from_json(payload, is_json=True)
    assert restored.total_degrees_of_freedom == structure.total_degrees_of_freedom
    assert (
        restored.total_internal_degrees_of_freedom
        == structure.total_internal_degrees_of_freedom
    )
    assert len(restored.zmatrices) == 1
    assert (
        restored.zmatrices[0].degrees_of_freedom
        == structure.zmatrices[0].degrees_of_freedom
    )
    assert np.array_equal(restored.hkl, structure.hkl)


def test_crystal_pickle_omits_profile_cache_and_rebuilds_it(data_dir: Path) -> None:
    """Pickling drops the transient profile cache and the restored crystal rebuilds it lazily."""
    structure = _famotidine(data_dir)
    cached = chisqd_inputs.get_profile_tensors(
        structure, 1, torch.float32, torch.device("cpu")
    )
    assert "_profile_tensor_cache" in structure.__dict__
    restored = pickle.loads(pickle.dumps(structure))
    assert "_profile_tensor_cache" not in restored.__dict__
    assert restored.name == structure.name
    assert np.array_equal(restored.profile, structure.profile)
    assert np.array_equal(restored.hkl, structure.hkl)
    first = chisqd_inputs.get_profile_tensors(
        restored, 1, torch.float32, torch.device("cpu")
    )
    assert "_profile_tensor_cache" in restored.__dict__
    second = chisqd_inputs.get_profile_tensors(
        restored, 1, torch.float32, torch.device("cpu")
    )
    assert first is second
    assert torch.allclose(first["M"], cached["M"])


def test_expansion_prefix_and_degrees_of_freedom(data_dir: Path) -> None:
    """Coordinate expansion, intensity prefixes and degree-of-freedom totals match the loaded structure."""
    s = _famotidine(data_dir)
    coords, elements, n_h, occus, frac, just_asym = (
        scattering.get_coords_occus_elements(s, False, False)
    )
    assert coords.shape == (20, 3)
    assert len(elements) == 20
    assert occus.shape == (20,)
    assert just_asym is False
    n_h_expanded, species_occus = scattering.get_expanded(
        s, False, frac, elements, occus, n_h, False
    )[1:]
    assert len(species_occus) == 80
    assert n_h_expanded is not None
    assert len(n_h_expanded) == 80
    asym_prefix = scattering.generate_intensity_calculation_prefix(
        s, just_asymmetric=True
    )
    full_prefix = scattering.generate_intensity_calculation_prefix(
        s, just_asymmetric=False
    )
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
    s.add_restraint(
        {"type": "distance", "atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5}
    )
    assert len(s.distance_restraints) == 1
    assert len(s.distance_restraints_no_H) == 1
    assert s.distance_restraints[0][2] == pytest.approx(2.0)
    assert s.distance_restraints[0][3] == pytest.approx(0.5)
    s.add_restraint(
        {
            "type": "angle",
            "atom1": "S2",
            "atom2": "C3",
            "atom3": "C4",
            "atom4": "C2",
            "value": 109.5,
            "weight": 0.25,
        }
    )
    assert len(s.angle_restraints) == 1
    assert len(s.angle_restraints_no_H) == 1
    s.add_restraint(
        {
            "type": "torsion",
            "atom1": "S2",
            "atom2": "C3",
            "atom3": "C4",
            "atom4": "C2",
            "value": 180.0,
            "weight": 0.1,
        }
    )
    assert len(s.torsion_restraints) == 1
    assert len(s.torsion_restraints_no_H) == 1


def test_add_restraint_rejects_missing_type_or_value(data_dir: Path) -> None:
    """Restraints without a recognised type or value raise clear errors."""
    s = _famotidine(data_dir)
    with pytest.raises(ValueError, match="restraint type"):
        s.add_restraint({"atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5})
    with pytest.raises(ValueError, match="restraint value"):
        s.add_restraint(
            {"type": "distance", "atom1": "S2", "atom2": "C3", "weight": 0.5}
        )


def _single_atom_prefix_structure(
    radiation: str,
    occu: float = 0.5,
    n_h: int = 0,
    hkl: np.ndarray | None = None,
) -> Crystal:
    """Create a one-carbon P1 structure for independent scattering-prefix checks."""
    s = Crystal(ignore_H_atoms=True, radiation=radiation)
    s.lattice = Lattice.cubic(10.0)
    s.space_group = resolve_space_group(it_number=1)
    s.sg_number = 1
    s.hkl = np.array([[1, 0, 0], [2, 1, 0]], dtype=float) if hkl is None else hkl
    s.zmatrices = [
        SimpleNamespace(
            initial_cartesian_no_H=np.zeros((1, 3)),
            elements_no_H=np.array(["C"]),
            n_H_connected=np.array([n_h]),
            occus_no_H=np.array([occu]),
        )
    ]
    return s


def test_intensity_prefix_matches_independent_xray_electron_and_neutron_formulas() -> (
    None
):
    """Scattering prefixes reproduce X-ray, electron and neutron formulas from the shipped tables."""
    with open(
        Path(gallop.__file__).parent / "data" / "atomic_scattering_params.json"
    ) as handle:
        xray_params = np.array(json.load(handle)["C"])
    with open(
        Path(gallop.__file__).parent / "data" / "neutron_scattering_length.json"
    ) as handle:
        neutron_length = json.load(handle)["C"]

    hkl = np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0]], dtype=float)
    structure = _single_atom_prefix_structure("X-ray", occu=0.5, hkl=hkl)
    dw = {"C": 2.0}
    prefix = scattering.generate_intensity_calculation_prefix(
        structure, debye_waller_factors=dw, just_asymmetric=True
    )
    g = np.sqrt(
        np.sum(
            np.dot(
                structure.hkl,
                structure.lattice.reciprocal_lattice_crystallographic.matrix,
            )
            ** 2,
            axis=1,
        )
    )
    s2 = (g / 2.0) ** 2
    fs_xray = 6 - 41.78214 * s2 * np.sum(
        xray_params[None, :, 0] * np.exp(-xray_params[None, :, 1] * s2[:, None]),
        axis=1,
    )
    expected_xray = (fs_xray * 0.5 * np.exp(-2.0 * s2)).reshape(-1, 1)
    assert prefix is not None
    assert np.allclose(prefix, expected_xray, atol=1e-10)
    assert prefix[0, 0] == pytest.approx(3.0)

    electron_structure = _single_atom_prefix_structure("electron", occu=0.5)
    electron_prefix = scattering.generate_intensity_calculation_prefix(
        electron_structure, debye_waller_factors=dw, just_asymmetric=True
    )
    non_zero = electron_structure.hkl.shape[0]
    g_e = np.sqrt(
        np.sum(
            np.dot(
                electron_structure.hkl,
                electron_structure.lattice.reciprocal_lattice_crystallographic.matrix,
            )
            ** 2,
            axis=1,
        )
    )
    s2_e = (g_e / 2.0) ** 2
    fs_e_base = 6 - 41.78214 * s2_e * np.sum(
        xray_params[None, :, 0] * np.exp(-xray_params[None, :, 1] * s2_e[:, None]),
        axis=1,
    )
    fs_e = 0.023934 * (6 - fs_e_base) / s2_e
    expected_electron = (fs_e * 0.5 * np.exp(-2.0 * s2_e)).reshape(-1, 1)
    assert electron_prefix is not None
    assert electron_prefix.shape == (non_zero, 1)
    assert np.allclose(electron_prefix, expected_electron, atol=1e-10)

    neutron_structure = _single_atom_prefix_structure("neutron", occu=0.5)
    neutron_prefix = scattering.generate_intensity_calculation_prefix(
        neutron_structure, debye_waller_factors=dw, just_asymmetric=True
    )
    g_n = np.sqrt(
        np.sum(
            np.dot(
                neutron_structure.hkl,
                neutron_structure.lattice.reciprocal_lattice_crystallographic.matrix,
            )
            ** 2,
            axis=1,
        )
    )
    s2_n = (g_n / 2.0) ** 2
    expected_neutron = (neutron_length * 0.5 * np.exp(-2.0 * s2_n)).reshape(-1, 1)
    assert neutron_prefix is not None
    assert np.allclose(neutron_prefix, expected_neutron, atol=1e-10)


def test_intensity_prefix_absorbs_h_occupancy_and_uses_dw_factors() -> None:
    """Absorbing hydrogen increases non-H occupancy by (1+n_H)/Z in the prefix."""
    structure = _single_atom_prefix_structure("X-ray", occu=0.5, n_h=2)
    structure.absorb_H_occu_increase = True
    prefix = scattering.generate_intensity_calculation_prefix(
        structure, debye_waller_factors={"C": 2.0}, just_asymmetric=True
    )
    base = _single_atom_prefix_structure("X-ray", occu=0.5)
    base_prefix = scattering.generate_intensity_calculation_prefix(
        base, debye_waller_factors={"C": 2.0}, just_asymmetric=True
    )
    assert prefix is not None and base_prefix is not None
    assert np.allclose(prefix, base_prefix * (3.0 / 6.0), atol=1e-12)


def test_prefix_empty_zmatrix_guard_logs_and_returns_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Calling prefix generation without Z-matrices logs a warning and returns None."""
    caplog.set_level("WARNING", logger="gallop.core.scattering")
    structure = Crystal(ignore_H_atoms=True)
    assert (
        scattering.generate_intensity_calculation_prefix(
            structure, just_asymmetric=False
        )
        is None
    )
    assert "No Z-matrices have been added" in caplog.text


def test_add_restraint_zm_index_path_documented_behaviour(data_dir: Path) -> None:
    """Supplying ZM indices appends a distance restraint using 1-based atom indices."""
    s = _famotidine(data_dir)
    s.add_restraint(
        {
            "type": "distance",
            "zm1": 1,
            "atom1": 1,
            "zm2": 1,
            "atom2": 2,
            "value": 2.0,
            "weight": 0.5,
        }
    )
    assert s.distance_restraints == [[0, 1, 2.0, 0.5]]
    assert s.distance_restraints_no_H == [[0, 1, 2.0, 0.5]]


def test_add_restraint_zm_index_path_honours_zero_indexing(data_dir: Path) -> None:
    """Zero-based indexing selects the same atoms as the default one-based selectors."""
    s = _famotidine(data_dir)
    s.add_restraint(
        {
            "type": "distance",
            "zm1": 0,
            "atom1": 0,
            "zm2": 0,
            "atom2": 1,
            "value": 2.0,
            "weight": 0.5,
        },
        indexing=0,
    )
    assert s.distance_restraints == [[0, 1, 2.0, 0.5]]
    assert s.distance_restraints_no_H == [[0, 1, 2.0, 0.5]]


def test_add_data_single_crystal_source_characterisation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DASH single-crystal metadata sets the structure source to the single-crystal label."""
    minimal = PxrdData(
        hkl=np.zeros((1, 3), dtype=np.int64),
        intensities=np.zeros(1, dtype=np.float64),
        inverse_covariance_matrix=np.eye(1, dtype=np.float64),
        lattice=Lattice.cubic(10.0),
        space_group=resolve_space_group(it_number=1),
        sg_number=1,
        source=DataSource.DASH,
        twotheta=np.array([10.0], dtype=np.float64),
        wavelength=1.5,
        single_crystal=True,
    )

    def fake_parser(
        filename: str,
        source: str,
        *,
        hklfile: str | None = None,
        percentage_cutoff: float = 20.0,
    ) -> PxrdData:
        """Return minimal single-crystal PXRD data regardless of filename."""
        del filename, source, hklfile, percentage_cutoff
        return minimal

    from gallop.io import registry as io_registry

    monkeypatch.setattr(io_registry, "parse_pxrd_data", fake_parser)
    s = Crystal(ignore_H_atoms=True)
    s.add_data("synthetic.sdi", source="DASH")
    assert s.source == "dash single crystal"
    assert s.single_crystal is True
    assert s.pawley_chisq is None
    assert s.centrosymmetric is False
    assert s.affine_matrices.shape == (1, 4, 4)


def test_get_coeffs_dwfactors_occus_direct_table_choice_and_h_absorption() -> None:
    """Scattering coefficients, occupancies and Debye-Waller factors follow radiation, source and H-absorption rules."""
    with open(
        Path(gallop.__file__).parent / "data" / "atomic_scattering_params.json"
    ) as handle:
        xray_params = json.load(handle)
    with open(
        Path(gallop.__file__).parent / "data" / "neutron_scattering_length.json"
    ) as handle:
        neutron_lengths = json.load(handle)
    lattice = Lattice.cubic(10.0)
    dummy = PmgStructure(
        lattice=lattice, species=[{"C": 0.75}], coords=[[0.0, 0.0, 0.0]]
    )

    xray = Crystal(ignore_H_atoms=True, radiation="X-ray")
    zs, coeffs, occus, dwfactors = scattering.get_coeffs_dwfactors_occus(
        xray, dummy, {}, None, from_cif=False
    )
    assert zs.tolist() == [6]
    assert occus.tolist() == pytest.approx([0.75])
    assert coeffs.shape == (1, 4, 2)
    assert np.allclose(coeffs[0], xray_params["C"])
    assert dwfactors.tolist() == pytest.approx([0.0])
    assert xray.cif_dw_factors is None

    zs, coeffs, _occus, dwfactors = scattering.get_coeffs_dwfactors_occus(
        xray, dummy, {"C": 2.5}, None, from_cif=False
    )
    assert zs.tolist() == [6]
    assert coeffs.shape == (1, 4, 2)
    assert np.allclose(coeffs[0], xray_params["C"])
    assert dwfactors.tolist() == pytest.approx([2.5])

    zs, coeffs, _occus, dwfactors = scattering.get_coeffs_dwfactors_occus(
        xray, dummy, {"C": 3.5}, None, from_cif=True
    )
    assert zs.tolist() == [6]
    assert coeffs.shape == (1, 4, 2)
    assert dwfactors.tolist() == pytest.approx([3.5])

    neutron = Crystal(ignore_H_atoms=True, radiation="neutron")
    zs, coeffs, occus, dwfactors = scattering.get_coeffs_dwfactors_occus(
        neutron, dummy, {"C": 1.25}, None, from_cif=False
    )
    assert zs.tolist() == [6]
    assert occus.tolist() == pytest.approx([0.75])
    assert coeffs.shape == (1, 1)
    assert coeffs[0, 0] == pytest.approx(neutron_lengths["C"])
    assert dwfactors.tolist() == pytest.approx([1.25])

    absorbing = Crystal(
        ignore_H_atoms=True, absorb_H_Z_increase=True, radiation="X-ray"
    )
    zs, coeffs, occus, _dwfactors = scattering.get_coeffs_dwfactors_occus(
        absorbing, dummy, {"C": 2.0}, np.array([2]), from_cif=False
    )
    assert zs.tolist() == [8]
    assert occus.tolist() == pytest.approx([0.75])
    assert np.allclose(coeffs[0], xray_params["O"])

    unknown = Crystal(ignore_H_atoms=True, radiation="X-ray")
    unknown_dummy = PmgStructure(
        lattice=lattice, species=["Og"], coords=[[0.0, 0.0, 0.0]]
    )
    with pytest.raises(ValueError, match="Unable to calculate intensity"):
        scattering.get_coeffs_dwfactors_occus(
            unknown, unknown_dummy, {}, None, from_cif=False
        )


def test_add_restraint_atom_names_span_two_zmatrices_and_map_no_h_indices() -> None:
    """Atom-name restraints use global indices across Z-matrices and the no-H atom table."""
    structure = Crystal(ignore_H_atoms=True)
    structure.zmatrices = [
        SimpleNamespace(atom_names=["C1", "H1", "N1"], atom_names_no_H=["C1", "N1"]),
        SimpleNamespace(atom_names=["O1", "H2"], atom_names_no_H=["O1"]),
    ]
    structure.add_restraint(
        {
            "type": "distance",
            "atom1": "C1",
            "atom2": "O1",
            "value": 2.0,
            "weight": 0.5,
        }
    )
    assert structure.distance_restraints == [[0, 3, 2.0, 0.5]]
    assert structure.distance_restraints_no_H == [[0, 2, 2.0, 0.5]]


def test_add_restraint_zm_filename_path_documented_behaviour(data_dir: Path) -> None:
    """Supplying Z-matrix filenames adds a distance restraint using 1-based atom indices."""
    structure = _famotidine(data_dir)
    structure.add_restraint(
        {
            "type": "distance",
            "zm1": "FOGVIG03_1.zmatrix",
            "atom1": 1,
            "zm2": "FOGVIG03_1.zmatrix",
            "atom2": 2,
            "value": 2.0,
            "weight": 0.5,
        }
    )
    assert structure.distance_restraints == [[0, 1, 2.0, 0.5]]
    assert structure.distance_restraints_no_H == [[0, 1, 2.0, 0.5]]


def test_add_restraint_zm_selectors_map_no_h_indices_across_zmatrices() -> None:
    """Z-matrix index/filename selectors map local atoms and labels into global tables."""
    structure = Crystal(ignore_H_atoms=True)
    structure.zmatrices = [
        SimpleNamespace(
            filename="/data/first.zmatrix",
            elements=["C", "H", "N"],
            elements_no_H=["C", "N"],
            atom_names=["C1", "H1", "N1"],
        ),
        SimpleNamespace(
            filename="/data/second.zmatrix",
            elements=["O", "H"],
            elements_no_H=["O"],
            atom_names=["O1", "H2"],
        ),
    ]
    structure.add_restraint(
        {
            "type": "distance",
            "zm1": "first.zmatrix",
            "atom1": 3,
            "zm2": 2,
            "atom2": "O1",
            "value": 2.0,
            "weight": 0.5,
        }
    )
    assert structure.distance_restraints == [[2, 3, 2.0, 0.5]]
    assert structure.distance_restraints_no_H == [[1, 2, 2.0, 0.5]]


def test_add_restraint_zm_selector_edge_cases() -> None:
    """Unique substrings resolve, ambiguous matches and hydrogen/unknown atoms raise clear errors."""
    structure = Crystal(ignore_H_atoms=True)
    structure.zmatrices = [
        SimpleNamespace(
            filename="/data/alpha_one.zmatrix",
            elements=["C", "H", "N"],
            elements_no_H=["C", "N"],
            atom_names=["C1", "H1", "N1"],
            atom_names_no_H=["C1", "N1"],
        ),
        SimpleNamespace(
            filename="/data/alpha_two.zmatrix",
            elements=["O", "H"],
            elements_no_H=["O"],
            atom_names=["O1", "H2"],
            atom_names_no_H=["O1"],
        ),
    ]
    structure.add_restraint(
        {
            "type": "distance",
            "zm1": "alpha_one.zmatrix",
            "atom1": "N1",
            "zm2": "alpha_two.zmatrix",
            "atom2": "O1",
            "value": 2.0,
            "weight": 0.5,
        }
    )
    assert structure.distance_restraints == [[2, 3, 2.0, 0.5]]
    assert structure.distance_restraints_no_H == [[1, 2, 2.0, 0.5]]

    def distance_restraint(**overrides: Any) -> dict[str, Any]:
        """Build a base distance restraint with selector overrides for edge assertions."""
        constraint: dict[str, Any] = {
            "type": "distance",
            "zm1": 1,
            "atom1": 1,
            "zm2": 1,
            "atom2": 2,
            "value": 2.0,
            "weight": 0.5,
        }
        constraint.update(overrides)
        return constraint

    with pytest.raises(ValueError, match="ambiguous"):
        structure.add_restraint(distance_restraint(zm1="alpha_"))
    with pytest.raises(ValueError, match="hydrogen"):
        structure.add_restraint(distance_restraint(atom1=2))
    with pytest.raises(ValueError, match="not found in Z-matrix"):
        structure.add_restraint(distance_restraint(atom1="missing"))
    with pytest.raises(ValueError, match="indexing must be 0 or 1"):
        structure.add_restraint(distance_restraint(), indexing=2)
    with pytest.raises(ValueError, match="Atom label"):
        structure.add_restraint(
            {
                "type": "distance",
                "atom1": 1,
                "atom2": "O1",
                "value": 2.0,
                "weight": 0.5,
            }
        )
    duplicate = Crystal(ignore_H_atoms=True)
    duplicate.zmatrices = [
        SimpleNamespace(
            filename="one.zmatrix",
            elements=["C", "C"],
            elements_no_H=["C", "C"],
            atom_names=["C1", "C1"],
            atom_names_no_H=["C1", "C1"],
        )
    ]
    with pytest.raises(ValueError, match="unique names"):
        duplicate.add_restraint(
            {
                "type": "distance",
                "atom1": "C1",
                "atom2": "C1",
                "value": 2.0,
                "weight": 0.5,
            }
        )
    with pytest.raises(ValueError, match="ambiguous in Z-matrix"):
        duplicate.add_restraint(
            {
                "type": "distance",
                "zm1": 1,
                "atom1": "C1",
                "zm2": 1,
                "atom2": "C1",
                "value": 2.0,
                "weight": 0.5,
            }
        )
    duplicate.add_restraint(
        {
            "type": "distance",
            "zm1": 1,
            "atom1": 1,
            "zm2": 1,
            "atom2": 2,
            "value": 2.0,
            "weight": 0.5,
        }
    )


def test_add_restraint_error_grammar_for_missing_angle_atom(data_dir: Path) -> None:
    """Angle restraint validation uses the grammatically correct article."""
    structure = _famotidine(data_dir)
    with pytest.raises(ValueError, match="An angle restraint requires atom4"):
        structure.add_restraint(
            {
                "type": "angle",
                "atom1": "S2",
                "atom2": "C3",
                "atom3": "C4",
                "value": 109.5,
                "weight": 0.5,
            }
        )


def test_add_restraint_zm_selectors_reject_invalid_or_partial_selections(
    data_dir: Path,
) -> None:
    """Out-of-range Z-matrices, unknown filenames and mixed selector use raise errors."""
    structure = _famotidine(data_dir)
    with pytest.raises(ValueError, match="out of range"):
        structure.add_restraint(
            {
                "type": "distance",
                "zm1": 2,
                "atom1": 1,
                "zm2": 1,
                "atom2": 2,
                "value": 2.0,
                "weight": 0.5,
            }
        )
    with pytest.raises(ValueError, match="did not match any loaded Z-matrix"):
        structure.add_restraint(
            {
                "type": "distance",
                "zm1": "missing.zmatrix",
                "atom1": 1,
                "zm2": 1,
                "atom2": 2,
                "value": 2.0,
                "weight": 0.5,
            }
        )
    with pytest.raises(ValueError, match="either specify a Z-matrix for all atoms"):
        structure.add_restraint(
            {
                "type": "distance",
                "zm1": 1,
                "atom1": 1,
                "atom2": "C3",
                "value": 2.0,
                "weight": 0.5,
            }
        )
