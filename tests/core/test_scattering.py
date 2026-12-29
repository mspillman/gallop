"""Scattering-table caching and vectorised prefix-equivalence tests."""

from __future__ import annotations

import json
from copy import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from pymatgen.core import Lattice
from pymatgen.core import Structure as PmgStructure

from gallop.core import chisqd, chisqd_inputs, scattering
from gallop.core.crystal import Crystal
from gallop.io import cif as io_cif
from gallop.io.zmatrix import add_zmatrix

_PREFIX_TOLERANCE = 1e-14
_CHISQD_TOLERANCE = 1e-12
_EXAMPLES = {
    "verap": ("Verap.sdi", ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]),
    "fam": ("Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
}
_CIF_FILES = {
    "verap": "synthetic_verap.cif",
    "fam": "synthetic_famotidine.cif",
}


def _example_crystal(data_dir: Path, dataset: str) -> Crystal:
    """Load a repository example structure with its Z-matrix fragments."""
    sdi, zmatrices = _EXAMPLES[dataset]
    structure = Crystal(name=f"scattering_{dataset}", ignore_H_atoms=True)
    structure.add_data(str(data_dir / sdi), source="DASH")
    for zmatrix in zmatrices:
        add_zmatrix(structure, str(data_dir / zmatrix), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _example_cif_crystal(data_dir: Path, test_data_dir: Path, dataset: str) -> Crystal:
    """Load a repository example structure with synthetic CIF coordinates."""
    sdi, _zmatrices = _EXAMPLES[dataset]
    structure = Crystal(name=f"scattering_cif_{dataset}", ignore_H_atoms=True)
    structure.add_data(str(data_dir / sdi), source="DASH")
    io_cif.get_cif_atomic_coords_and_species(
        structure, str(test_data_dir / "cif" / _CIF_FILES[dataset])
    )
    return structure


def _relative_max_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Return max|actual-expected| divided by max|expected|."""
    actual_array = np.asarray(actual, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)
    assert actual_array.shape == expected_array.shape
    if expected_array.size == 0:
        return 0.0
    scale = max(float(np.max(np.abs(expected_array))), 1e-30)
    return float(np.max(np.abs(actual_array - expected_array)) / scale)


def _loop_prefix_oracle(
    crystal: Crystal,
    debye_waller_factors: dict[str, float] | None = None,
    just_asymmetric: bool = False,
    from_cif: bool = False,
) -> np.ndarray | None:
    """Build the intensity prefix with the original scalar reflection/atom loops."""
    if debye_waller_factors is None:
        debye_waller_factors = {}
    if len(crystal.zmatrices) == 0 and not from_cif:
        return None
    (
        _all_atoms_coords,
        all_atoms_elements,
        all_atoms_n_H_connected,
        all_occus,
        fractional_coords,
        just_asymmetric,
    ) = scattering.get_coords_occus_elements(crystal, from_cif, just_asymmetric)
    fractional_expanded, n_H_connected_expanded, species_occus_expanded = (
        scattering.get_expanded(
            crystal,
            just_asymmetric,
            fractional_coords,
            all_atoms_elements,
            all_occus,
            all_atoms_n_H_connected,
            from_cif,
        )
    )
    dummy_structure = PmgStructure(
        lattice=crystal.lattice,
        species=species_occus_expanded,
        coords=fractional_expanded,
    )
    zs, coeffs, occus, dwfactors = scattering.get_coeffs_dwfactors_occus(
        crystal,
        dummy_structure,
        debye_waller_factors,
        n_H_connected_expanded,
        from_cif,
    )
    g_hkl = np.sqrt(
        np.sum(
            np.dot(
                crystal.hkl,
                crystal.lattice.reciprocal_lattice_crystallographic.matrix,
            )
            ** 2,
            axis=1,
        )
    )
    s2 = (g_hkl / 2) ** 2
    dw_correction: list[np.ndarray] = []
    for x in s2:
        dw_correction.append(np.exp(-1 * dwfactors * x))
    if "neutron" in crystal.radiation:
        fs_arr = np.tile(coeffs, (1, s2.shape[0])).T
    else:
        fs_parts: list[np.ndarray] = []
        for x in s2:
            fs_parts.append(
                zs
                - 41.78214
                * x
                * np.sum(coeffs[:, :, 0] * np.exp(-coeffs[:, :, 1] * x), axis=1)
            )
        if fs_parts:
            fs_arr = np.array(fs_parts)
        else:
            fs_arr = np.empty((0, zs.shape[0]), dtype=np.float64)
        if "electron" in crystal.radiation:
            prefactor = 0.023934
            fs_arr = prefactor * (zs.reshape(1, -1) - fs_arr) / s2.reshape(-1, 1)
    dw_array = np.array(dw_correction).astype(float)
    prefix = np.empty_like(fs_arr)
    if (
        crystal.ignore_H_atoms
        and crystal.absorb_H_occu_increase
        and n_H_connected_expanded is None
    ):
        raise ValueError(
            "attached hydrogen counts are required for occupancy absorption"
        )
    for i in range(fs_arr.shape[0]):
        for j in range(fs_arr.shape[1]):
            if crystal.ignore_H_atoms and crystal.absorb_H_occu_increase:
                assert n_H_connected_expanded is not None
                new_occu = (1 + n_H_connected_expanded[j]) / zs[j]
                prefix[i][j] = fs_arr[i][j] * occus[j] * dw_array[i][j] * new_occu
            else:
                prefix[i][j] = fs_arr[i][j] * occus[j] * dw_array[i][j]
    return prefix


def _check_prefix_against_oracle(
    crystal: Crystal,
    debye_waller_factors: dict[str, float],
    just_asymmetric: bool,
    from_cif: bool,
) -> np.ndarray:
    """Assert the vectorised prefix matches the scalar-loop oracle within tolerance."""
    actual = scattering.generate_intensity_calculation_prefix(
        crystal,
        debye_waller_factors=debye_waller_factors,
        just_asymmetric=just_asymmetric,
        from_cif=from_cif,
    )
    expected = _loop_prefix_oracle(
        crystal,
        debye_waller_factors=debye_waller_factors,
        just_asymmetric=just_asymmetric,
        from_cif=from_cif,
    )
    assert actual is not None
    assert expected is not None
    assert _relative_max_error(actual, expected) <= _PREFIX_TOLERANCE
    return actual


def _fixed_dofs(
    structure: Crystal, n_samples: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic float64 external and internal coordinates."""
    rng = np.random.default_rng(2024)
    external = rng.random((n_samples, structure.total_external_degrees_of_freedom))
    n_position = structure.total_position_degrees_of_freedom
    external[:, n_position:] = rng.uniform(
        -1.0,
        1.0,
        (n_samples, structure.total_rotation_degrees_of_freedom),
    )
    internal = rng.uniform(
        -np.pi,
        np.pi,
        (n_samples, structure.total_internal_degrees_of_freedom),
    )
    return external.astype(np.float64), internal.astype(np.float64)


def _evaluate_chisqd_and_profile(
    structure: Crystal,
    external: np.ndarray,
    internal: np.ndarray,
    profile_tensors: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate intensity and profile chi-squared for one structure state."""
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_samples=len(external),
        device=torch.device("cpu"),
        dtype=torch.float64,
        verbose=False,
        requires_grad=False,
    )
    intensity_chisqd = chisqd.get_chisqd(
        inputs, backend="reference", allow_compile=False
    )
    profile_chisqd = chisqd.get_chisqd(
        inputs,
        profile=profile_tensors,
        backend="reference",
        allow_compile=False,
    )
    return (
        intensity_chisqd.detach().cpu().numpy(),
        profile_chisqd.detach().cpu().numpy(),
    )


def test_scattering_tables_are_loaded_once_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated scattering lookups load each radiation table only once."""
    scattering._load_scattering_table.cache_clear()
    real_load = json.load
    load_count = 0

    def counting_load(handle: Any) -> Any:
        """Count JSON table loads while delegating to the real loader."""
        nonlocal load_count
        load_count += 1
        return real_load(handle)

    monkeypatch.setattr(scattering.json, "load", counting_load)
    lattice = Lattice.cubic(10.0)
    dummy = PmgStructure(
        lattice=lattice,
        species=[{"C": 0.75}],
        coords=[[0.0, 0.0, 0.0]],
    )
    try:
        xray = Crystal(ignore_H_atoms=True, radiation="X-ray")
        for _ in range(3):
            scattering.get_coeffs_dwfactors_occus(xray, dummy, {}, None, from_cif=False)
        assert load_count == 1
        xray_info = scattering._load_scattering_table.cache_info()
        assert xray_info.misses == 1
        assert xray_info.hits == 2

        neutron = Crystal(ignore_H_atoms=True, radiation="neutron")
        for _ in range(3):
            scattering.get_coeffs_dwfactors_occus(
                neutron, dummy, {}, None, from_cif=False
            )
        assert load_count == 2
        neutron_info = scattering._load_scattering_table.cache_info()
        assert neutron_info.misses == 2
        assert neutron_info.hits == 4

        scattering.get_coeffs_dwfactors_occus(xray, dummy, {}, None, from_cif=False)
        assert load_count == 2
        assert scattering._load_scattering_table.cache_info().hits == 5
    finally:
        scattering._load_scattering_table.cache_clear()


def test_packaged_scattering_data_tables_load_and_validate() -> None:
    """Packaged atomic-number and scattering tables cover expected entries and reject malformed data."""
    scattering._load_scattering_table.cache_clear()
    scattering._load_atomic_numbers.cache_clear()
    atomic = scattering._load_atomic_numbers()
    assert scattering._load_atomic_numbers.cache_info().hits == 0
    assert scattering._load_atomic_numbers() is atomic
    assert scattering._load_atomic_numbers.cache_info().hits == 1
    assert atomic[1] == "H"
    assert atomic[118] == "Og"
    assert len(atomic) == 118
    xray = scattering._load_scattering_table(False)
    neutron = scattering._load_scattering_table(True)
    assert len(xray) >= 90
    assert "C" in xray and len(xray["C"]) == 4
    assert "H" in neutron
    with pytest.raises(ValueError, match="non-empty object"):
        scattering._validate_scattering_table({}, is_neutron=True)
    with pytest.raises(ValueError, match="finite"):
        scattering._validate_scattering_table({"H": float("nan")}, is_neutron=True)
    with pytest.raises(ValueError, match="4 pairs"):
        scattering._validate_scattering_table({"C": [[1.0, 2.0]]}, is_neutron=False)
    with pytest.raises(ValueError, match="invalid values"):
        scattering._validate_scattering_table(
            {"C": [[1.0, float("inf")], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]},
            is_neutron=False,
        )


def test_hydrogen_absorption_reports_failing_atomic_number() -> None:
    """Missing absorbed-hydrogen coefficients name the derived atomic number and host symbol."""
    lattice = Lattice.cubic(10.0)
    dummy = PmgStructure(
        lattice=lattice,
        species=[{"C": 0.75}],
        coords=[[0.0, 0.0, 0.0]],
    )
    absorbing = Crystal(
        ignore_H_atoms=True, absorb_H_Z_increase=True, radiation="X-ray"
    )
    with pytest.raises(ValueError, match=r"atomic number 206 \(from C\)"):
        scattering.get_coeffs_dwfactors_occus(
            absorbing, dummy, {}, np.array([200]), from_cif=False
        )


def test_famotidine_absorbed_hydrogen_atomic_numbers_use_fixed_counts(
    data_dir: Path,
) -> None:
    """Known Famotidine heavy atoms absorb their attached hydrogens into the expected Z values."""
    structure = _example_crystal(data_dir, "fam")
    structure.absorb_H_Z_increase = True
    coords, elements, n_h, occus, fractional, just_asymmetric = (
        scattering.get_coords_occus_elements(structure, False, True)
    )
    fractional_expanded, n_h_expanded, species = scattering.get_expanded(
        structure, just_asymmetric, fractional, elements, occus, n_h, False
    )
    dummy = PmgStructure(
        lattice=structure.lattice,
        species=species,
        coords=fractional_expanded,
    )
    zs, _coeffs, _occus, _dw = scattering.get_coeffs_dwfactors_occus(
        structure, dummy, {}, n_h_expanded, False
    )
    assert zs[:4].tolist() == [16, 8, 8, 8]


def test_vectorised_prefix_matches_scalar_loop_oracle(
    data_dir: Path, test_data_dir: Path
) -> None:
    """Vectorised prefixes agree with the scalar-loop oracle across radiation and paths."""
    for dataset in ("verap", "fam"):
        base = _example_crystal(data_dir, dataset)
        debye = chisqd_inputs.get_dw_factors(base)
        for radiation in ("X-ray", "electron", "neutron"):
            for just_asymmetric in (False, True):
                for dw_factors in ({}, debye):
                    variant = copy(base)
                    variant.radiation = radiation
                    _check_prefix_against_oracle(
                        variant, dw_factors, just_asymmetric, from_cif=False
                    )
                for absorb_z, absorb_occu in (
                    (True, False),
                    (False, True),
                    (True, True),
                ):
                    variant = copy(base)
                    variant.radiation = radiation
                    variant.absorb_H_Z_increase = absorb_z
                    variant.absorb_H_occu_increase = absorb_occu
                    _check_prefix_against_oracle(
                        variant, debye, just_asymmetric, from_cif=False
                    )
        cif_base = _example_cif_crystal(data_dir, test_data_dir, dataset)
        for radiation in ("X-ray", "electron", "neutron"):
            for just_asymmetric in (False, True):
                variant = copy(cif_base)
                variant.radiation = radiation
                _check_prefix_against_oracle(
                    variant, debye, just_asymmetric, from_cif=True
                )


def test_vectorised_prefix_with_explicit_hydrogens_matches_oracle(
    data_dir: Path,
) -> None:
    """Vectorised prefixes including explicit hydrogens match the scalar-loop oracle."""
    base = _example_crystal(data_dir, "fam")
    debye = chisqd_inputs.get_dw_factors(base)
    for radiation in ("X-ray", "electron", "neutron"):
        for just_asymmetric, n_atoms in ((False, 140), (True, 35)):
            variant = copy(base)
            variant.ignore_H_atoms = False
            variant.radiation = radiation
            actual = _check_prefix_against_oracle(
                variant, debye, just_asymmetric, from_cif=False
            )
            assert actual.shape == (base.hkl.shape[0], n_atoms)


def test_zero_reflection_prefix_shape_and_oracle_equivalence(
    data_dir: Path,
) -> None:
    """Empty reflection lists give a (0, n_atoms) prefix matching the oracle."""
    base = _example_crystal(data_dir, "fam")
    debye = chisqd_inputs.get_dw_factors(base)
    atom_counts = {
        (True, False): 80,
        (True, True): 20,
        (False, False): 140,
        (False, True): 35,
    }
    for (ignore_h_atoms, just_asymmetric), n_atoms in atom_counts.items():
        for radiation in ("X-ray", "electron", "neutron"):
            variant = copy(base)
            variant.ignore_H_atoms = ignore_h_atoms
            variant.radiation = radiation
            variant.hkl = np.zeros((0, 3), dtype=np.int64)
            actual = _check_prefix_against_oracle(
                variant, debye, just_asymmetric, from_cif=False
            )
            assert actual.shape == (0, n_atoms)


def test_vectorised_prefix_chunk_boundaries_match_oracle(data_dir: Path) -> None:
    """Vectorised prefixes crossing the reflection chunk boundary match the oracle."""
    base = _example_crystal(data_dir, "fam")
    debye = chisqd_inputs.get_dw_factors(base)
    n_reflections = scattering._REFLECTION_CHUNK_SIZE + 37
    n_repeats = int(np.ceil(n_reflections / base.hkl.shape[0]))
    chunked = copy(base)
    chunked.hkl = np.tile(base.hkl, (n_repeats, 1))[:n_reflections]
    for radiation in ("X-ray", "electron"):
        variant = copy(chunked)
        variant.radiation = radiation
        actual = _check_prefix_against_oracle(variant, debye, False, from_cif=False)
        assert actual.shape == (n_reflections, 80)


def test_vectorised_prefix_preserves_chisqd_and_profile_chisqd(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vectorised prefixes preserve intensity and profile chi-squared against the oracle."""
    for dataset in ("verap", "fam"):
        base = _example_crystal(data_dir, dataset)
        external, internal = _fixed_dofs(base)
        profile_tensors = chisqd_inputs.get_profile_tensors(
            base, 16, torch.float64, torch.device("cpu")
        )
        for radiation in ("X-ray", "electron", "neutron"):
            variant = copy(base)
            variant.radiation = radiation
            new_intensity, new_profile = _evaluate_chisqd_and_profile(
                variant, external, internal, profile_tensors
            )
            with monkeypatch.context() as patch:
                patch.setattr(
                    scattering,
                    "generate_intensity_calculation_prefix",
                    _loop_prefix_oracle,
                )
                old_intensity, old_profile = _evaluate_chisqd_and_profile(
                    variant, external, internal, profile_tensors
                )
            assert (
                _relative_max_error(new_intensity, old_intensity) <= _CHISQD_TOLERANCE
            )
            assert _relative_max_error(new_profile, old_profile) <= _CHISQD_TOLERANCE


def test_vectorised_cif_prefix_preserves_chisqd(
    data_dir: Path, test_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vectorised CIF-path prefixes preserve chi-squared against the oracle."""
    for dataset in ("verap", "fam"):
        base = _example_cif_crystal(data_dir, test_data_dir, dataset)
        for radiation in ("X-ray", "electron", "neutron"):
            variant = copy(base)
            variant.radiation = radiation
            new_chisqd = chisqd.get_chisqd_from_cif(
                variant,
                dtype=torch.float64,
                device=torch.device("cpu"),
                backend="reference",
                allow_compile=False,
            )
            with monkeypatch.context() as patch:
                patch.setattr(
                    scattering,
                    "generate_intensity_calculation_prefix",
                    _loop_prefix_oracle,
                )
                old_chisqd = chisqd.get_chisqd_from_cif(
                    variant,
                    dtype=torch.float64,
                    device=torch.device("cpu"),
                    backend="reference",
                    allow_compile=False,
                )
            assert (
                _relative_max_error(np.asarray(new_chisqd), np.asarray(old_chisqd))
                <= _CHISQD_TOLERANCE
            )
