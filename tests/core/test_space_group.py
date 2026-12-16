"""Setting-aware space-group resolution, affine and intensity-expansion tests."""

from __future__ import annotations

import numpy as np
import pytest
import spglib
import torch
from pymatgen.core import Lattice
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.groups import SpaceGroup

from gallop.core import chisqd, chisqd_inputs, intensities
from gallop.core.backends.selector import BackendUnavailableError
from gallop.core.crystal import Crystal
from gallop.core.space_group import (
    ResolvedSpaceGroup,
    resolve_space_group,
    same_symmetry_operations,
    validate_cell_compatibility,
    validate_space_group_operations,
)

_LAUE_POINT_GROUPS = {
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
}

_NONSTANDARD_CASES: tuple[
    tuple[int, str, tuple[float, float, float, float, float, float]], ...
] = (
    (14, "3", (10.0, 11.0, 12.0, 90.0, 105.0, 90.0)),
    (9, "c1", (10.0, 11.0, 12.0, 90.0, 90.0, 105.0)),
)


def _spglib_operations(hall_number: int) -> tuple[SymmOp, ...]:
    """Return one Hall setting's spglib database operations as pymatgen SymmOps."""
    data = spglib.get_symmetry_from_database(hall_number)
    return tuple(
        SymmOp.from_rotation_and_translation(
            np.asarray(rotation, dtype=np.float64),
            np.asarray(translation, dtype=np.float64),
        )
        for rotation, translation in zip(
            data["rotations"], data["translations"], strict=True
        )
    )


def _relative_max_error(left: torch.Tensor, right: torch.Tensor) -> float:
    """Return max absolute error relative to the largest right-hand magnitude."""
    scale = max(float(right.abs().max().item()), 1e-30)
    return float((left - right).abs().max().item() / scale)


def _synthetic_cif_crystal(
    it_number: int,
    setting: str,
    cell: tuple[float, float, float, float, float, float],
) -> Crystal:
    """Build a deterministic synthetic Crystal with a resolved setting and CIF coordinates."""
    resolved = resolve_space_group(it_number=it_number, setting=setting)
    crystal = Crystal(name=f"synthetic_sg{it_number}_{setting}", ignore_H_atoms=True)
    crystal.lattice = Lattice.from_parameters(*cell)
    crystal.space_group = resolved
    crystal.sg_number = it_number
    crystal.sg_setting = setting
    crystal.centrosymmetric = crystal.check_centre_of_symmetry()
    crystal.affine_matrices = crystal.get_affine_matrices()
    rng = np.random.default_rng(1000 + it_number)
    hkl = rng.integers(-4, 5, size=(48, 3)).astype(np.int64)
    hkl = hkl[~np.all(hkl == 0, axis=1)]
    n_refl = len(hkl)
    crystal.hkl = hkl.astype(np.float64)
    crystal.intensities = rng.random(n_refl) + 0.5
    crystal.inverse_covariance_matrix = np.eye(n_refl, dtype=np.float64)
    crystal.cif_species_no_H = ["C", "N", "O"]
    crystal.cif_frac_coords_no_H = rng.random((3, 3))
    crystal.CIF_dw_factors = {"C": 2.0, "N": 2.5, "O": 3.0}
    crystal.total_external_degrees_of_freedom = 0
    crystal.total_internal_degrees_of_freedom = 0
    return crystal


@pytest.mark.parametrize("sg_number", [1, 2, 14, 19, 148, 225])
def test_standard_settings_match_pymatgen_operations(sg_number: int) -> None:
    """Default International Tables settings resolve to pymatgen-equivalent operations."""
    resolved = resolve_space_group(it_number=sg_number)
    pymatgen_group = SpaceGroup.from_int_number(sg_number)
    assert resolved.int_number == sg_number
    assert resolved.is_standard is True
    assert resolved.is_centrosymmetric is (
        pymatgen_group.point_group in _LAUE_POINT_GROUPS
    )
    assert same_symmetry_operations(resolved.symmetry_ops, pymatgen_group.symmetry_ops)
    assert resolved.affine_matrices.shape == (
        len(pymatgen_group.symmetry_ops),
        4,
        4,
    )


@pytest.mark.parametrize(
    ("sg_number", "setting", "hall_number", "choice", "symbol"),
    [
        (14, "c1", 84, "c1", "P 1 1 21/a"),
        (14, "3", 83, "b3", "P 1 21/a 1"),
        (9, "c1", 45, "c1", "A 1 1 a"),
        (88, "2", 365, "2", "I 41/a"),
        (148, "R", 437, "R", "R -3"),
    ],
)
def test_nonstandard_settings_match_spglib_affine_matrices(
    sg_number: int,
    setting: str,
    hall_number: int,
    choice: str,
    symbol: str,
) -> None:
    """Non-standard settings resolve to the matching spglib setting and affine matrices."""
    resolved = resolve_space_group(it_number=sg_number, setting=setting)
    assert resolved.int_number == sg_number
    assert resolved.hall_number == hall_number
    assert resolved.choice == choice
    assert resolved.symbol == symbol
    assert resolved.is_standard is False
    spglib_ops = _spglib_operations(hall_number)
    assert same_symmetry_operations(resolved.symmetry_ops, spglib_ops)
    expected_affines = np.asarray(
        [operation.affine_matrix for operation in spglib_ops], dtype=np.float64
    )
    assert np.allclose(resolved.affine_matrices, expected_affines)
    assert resolved.is_centrosymmetric is any(
        np.allclose(operation.affine_matrix[:3, :3], -np.eye(3), atol=1e-6)
        for operation in spglib_ops
    )


def test_nonstandard_rhombohedral_setting_matches_pymatgen_hexagonal_contrast() -> None:
    """Rhombohedral R and hexagonal H settings of SG 148 resolve to different operation sets."""
    hexagonal = resolve_space_group(it_number=148, setting="H")
    rhombohedral = resolve_space_group(it_number=148, setting="R")
    pymatgen_hexagonal = SpaceGroup("R-3:H")
    pymatgen_rhombohedral = SpaceGroup("R-3:R")
    assert hexagonal.is_standard is True
    assert rhombohedral.is_standard is False
    assert len(hexagonal.symmetry_ops) == 18
    assert len(rhombohedral.symmetry_ops) == 6
    assert same_symmetry_operations(
        hexagonal.symmetry_ops, pymatgen_hexagonal.symmetry_ops
    )
    assert same_symmetry_operations(
        rhombohedral.symmetry_ops, pymatgen_rhombohedral.symmetry_ops
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "no space-group identifiers"),
        ({"it_number": 14, "setting": "bogus"}, "unknown setting"),
        ({"it_number": 14, "setting": "99"}, "unknown setting"),
        ({"it_number": 0}, "between 1 and 230"),
        ({"it_number": 231}, "between 1 and 230"),
        (
            {"it_number": 14, "setting": "b3", "hermann_mauguin": "P 1 21/c 1"},
            "inconsistent",
        ),
        ({"hermann_mauguin": "P 99/c"}, "unknown Hermann-Mauguin"),
        ({"hall_symbol": "-P bogus"}, "unknown Hall symbol"),
        ({"setting": "b1"}, "requires an International Tables number"),
        (
            {"it_number": 14, "setting": "b1", "symmetry_operations": ["not an op"]},
            "symmetry operation",
        ),
    ],
    ids=[
        "none",
        "unknown-setting-name",
        "numeric-setting-out-of-range",
        "number-too-small",
        "number-too-large",
        "symbol-setting-mismatch",
        "unknown-hm",
        "unknown-hall",
        "setting-without-number",
        "malformed-operation",
    ],
)
def test_resolve_space_group_rejects_unknown_or_inconsistent_metadata(
    kwargs: dict[str, object], match: str
) -> None:
    """Unknown, malformed or mutually inconsistent space-group metadata fails clearly."""
    with pytest.raises(ValueError, match=match):
        resolve_space_group(**kwargs)


def test_operation_validation_checks_closure_identity_and_cell_compatibility() -> None:
    """Operation validation rejects non-groups, duplicates a missing identity and bad cells."""
    identity = SymmOp.from_rotation_and_translation(np.eye(3), np.zeros(3))
    inversion = SymmOp.from_rotation_and_translation(-np.eye(3), np.zeros(3))
    glide = SymmOp.from_xyz_str("x+1/2, -y+1/2, z")
    with pytest.raises(ValueError, match="not closed"):
        validate_space_group_operations([identity, inversion, glide])
    with pytest.raises(ValueError, match="duplicates"):
        validate_space_group_operations([identity, identity])
    with pytest.raises(ValueError, match="identity"):
        validate_space_group_operations([SymmOp.from_xyz_str("-x, -y, -z")])

    resolved = resolve_space_group(it_number=14, setting="b1")
    compatible = Lattice.from_parameters(
        17.76619, 5.33365, 18.31337, 90.0, 123.6388, 90.0
    )
    incompatible = Lattice.from_parameters(10.0, 11.0, 12.0, 90.0, 105.0, 105.0)
    validate_cell_compatibility(resolved.symmetry_ops, compatible)
    with pytest.raises(ValueError, match="incompatible"):
        validate_cell_compatibility(resolved.symmetry_ops, incompatible)
    with pytest.raises(ValueError, match="incompatible"):
        resolve_space_group(it_number=14, setting="b1", lattice=incompatible)


def test_crystal_affines_centrosymmetry_and_json_round_trip_preserve_setting() -> None:
    """Crystal uses setting-aware affines/centrosymmetry and preserves them through JSON."""
    crystal = _synthetic_cif_crystal(
        14, "3", (17.76619, 5.33365, 18.31337, 90.0, 123.6388, 90.0)
    )
    resolved = crystal.space_group
    assert isinstance(resolved, ResolvedSpaceGroup)
    assert resolved.choice == "b3"
    assert np.allclose(crystal.affine_matrices, resolved.affine_matrices)
    assert crystal.check_centre_of_symmetry() is True
    assert crystal.centrosymmetric is True

    restored = Crystal()
    restored.from_json(crystal.to_json(return_json=False), is_json=False)
    assert restored.space_group == resolved
    assert restored.space_group is not None
    assert restored.space_group.choice == "b3"
    assert restored.sg_setting == "3"
    assert restored.check_centre_of_symmetry() is True
    assert np.allclose(restored.get_affine_matrices(), crystal.affine_matrices)

    acentric = _synthetic_cif_crystal(9, "c1", (10.0, 11.0, 12.0, 90.0, 90.0, 105.0))
    assert acentric.space_group is not None
    assert acentric.space_group.choice == "c1"
    assert acentric.check_centre_of_symmetry() is False
    assert acentric.affine_matrices.shape == (4, 4, 4)

    incompatible = Crystal(ignore_H_atoms=True)
    incompatible.lattice = Lattice.from_parameters(10.0, 11.0, 12.0, 90.0, 105.0, 105.0)
    incompatible.space_group = resolve_space_group(it_number=14, setting="3")
    with pytest.raises(ValueError, match="incompatible"):
        incompatible.get_affine_matrices()


@pytest.mark.parametrize(
    ("it_number", "setting", "cell"),
    _NONSTANDARD_CASES,
    ids=["centric-b3", "acentric-c1"],
)
def test_nonstandard_settings_reference_intensities_use_generic_expansion(
    it_number: int,
    setting: str,
    cell: tuple[float, float, float, float, float, float],
) -> None:
    """Non-standard settings bypass the dedicated branch table and match generic expansion."""
    crystal = _synthetic_cif_crystal(it_number, setting, cell)
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cpu"),
        dtype=torch.float64,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    assert inputs.asymmetric_frac_coords is not None
    assert inputs.use_dedicated_branch is False
    coords = inputs.asymmetric_frac_coords
    reference = intensities.calculate_intensities(inputs, coords, backend="reference")
    expanded = intensities.get_symmetry_equivalent_points(
        coords, inputs.nsamples_ones, inputs.affine
    )
    oracle = intensities.intensities_from_full_cell_contents(
        expanded, inputs.hkl, inputs.prefix_full, inputs.centrosymmetric
    )
    assert torch.allclose(reference, oracle, atol=1e-10)

    branch = intensities._calculate_intensities_body(
        coords,
        inputs.hkl,
        inputs.prefix_full,
        inputs.prefix_asym,
        inputs.nsamples_ones,
        inputs.affine,
        inputs.centrosymmetric,
        it_number,
        True,
    )
    assert _relative_max_error(branch, reference) > 0.1

    with pytest.raises(BackendUnavailableError, match="no dedicated branch"):
        intensities.calculate_intensities(inputs, coords, backend="compile")

    chisqd_reference = chisqd.calc_int_chisqd(
        reference,
        inputs.inv_cov,
        inputs.observed,
        inputs.chisqd_scale_sum_1_1,
    )
    chisqd_from_cif = chisqd.get_chisqd_from_cif(
        crystal,
        dtype=torch.float64,
        device=torch.device("cpu"),
        backend="reference",
    )
    assert np.allclose(
        chisqd_from_cif,
        chisqd_reference.detach().cpu().numpy(),
        atol=1e-10,
    )


@pytest.mark.triton
@pytest.mark.parametrize(
    ("it_number", "setting", "cell"),
    _NONSTANDARD_CASES,
    ids=["centric-b3", "acentric-c1"],
)
def test_nonstandard_setting_fused_intensities_and_chisqd_match_reference(
    it_number: int,
    setting: str,
    cell: tuple[float, float, float, float, float, float],
) -> None:
    """The space-group-agnostic fused kernel matches reference for a non-standard setting."""
    crystal = _synthetic_cif_crystal(it_number, setting, cell)
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cuda"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    assert inputs.asymmetric_frac_coords is not None
    assert inputs.use_dedicated_branch is False
    coords = inputs.asymmetric_frac_coords
    reference = intensities.calculate_intensities(inputs, coords, backend="reference")
    fused = intensities.calculate_intensities(inputs, coords, backend="fused")
    assert _relative_max_error(fused, reference) <= 2e-4
    chisqd_reference = chisqd.calc_int_chisqd(
        reference,
        inputs.inv_cov,
        inputs.observed,
        inputs.chisqd_scale_sum_1_1,
    )
    chisqd_fused = chisqd.calc_int_chisqd(
        fused,
        inputs.inv_cov,
        inputs.observed,
        inputs.chisqd_scale_sum_1_1,
    )
    assert _relative_max_error(chisqd_fused, chisqd_reference) <= 1e-5
