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

_ORIGIN_CHOICE_CASES: tuple[
    tuple[int, str, tuple[float, float, float, float, float, float]], ...
] = (
    (48, "1", (10.0, 11.0, 12.0, 90.0, 90.0, 90.0)),
    (50, "1", (10.0, 11.0, 12.0, 90.0, 90.0, 90.0)),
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
    setting: str | None,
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


def test_single_setting_group_normalises_numeric_setting_choice() -> None:
    """A single-setting group keeps an empty canonical choice for numeric setting tokens."""
    default = resolve_space_group(it_number=2)
    numeric = resolve_space_group(it_number=2, setting="1")
    suffixed = resolve_space_group(hermann_mauguin="P -1:1")
    assert default.choice == ""
    assert numeric.choice == ""
    assert suffixed.choice == ""
    assert numeric.hall_number == default.hall_number == 2
    assert numeric == default
    assert suffixed == default
    assert ResolvedSpaceGroup.from_dict(numeric.as_dict()) == default

    crystal = _synthetic_cif_crystal(2, "1", (10.0, 11.0, 12.0, 90.0, 90.0, 90.0))
    assert crystal.space_group == default
    restored = Crystal()
    restored.from_json(crystal.to_json(return_json=False), is_json=False)
    assert restored.space_group == default
    assert restored.space_group is not None
    assert restored.space_group.choice == ""


@pytest.mark.parametrize(
    ("sg_number", "setting", "cell"),
    _ORIGIN_CHOICE_CASES,
    ids=["sg48-choice1", "sg50-choice1"],
)
def test_origin_choice_settings_match_spglib_operations(
    sg_number: int,
    setting: str,
    cell: tuple[float, float, float, float, float, float],
) -> None:
    """Origin-choice-1 settings match spglib operations with fractional inversion."""
    resolved = resolve_space_group(it_number=sg_number, setting=setting)
    assert resolved.int_number == sg_number
    assert resolved.hall_number is not None
    assert resolved.is_standard is True
    assert resolved.is_centrosymmetric is True
    assert resolved.has_origin_centered_inversion is False
    database_ops = _spglib_operations(resolved.hall_number)
    assert same_symmetry_operations(resolved.symmetry_ops, database_ops)
    validate_cell_compatibility(resolved.symmetry_ops, Lattice.from_parameters(*cell))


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
        ({"hermann_mauguin": "R -3:R", "setting": "H"}, "inconsistent"),
        ({"hermann_mauguin": "P 21/c:bogus"}, "unknown setting"),
        ({"hermann_mauguin": "R -3:"}, "suffix"),
        ({"hall_symbol": "P 32", "setting": "1"}, "ambiguous"),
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
        "conflicting-suffix-setting",
        "unknown-suffix-setting",
        "empty-suffix",
        "ambiguous-setting",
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
    assert crystal.space_group is not None
    assert inputs.centrosymmetric is (crystal.space_group.has_origin_centered_inversion)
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
    if it_number in intensities.DEDICATED_SPACE_GROUPS:
        assert _relative_max_error(branch, reference) > 0.1
    else:
        assert torch.allclose(branch, reference, atol=1e-10)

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


@pytest.mark.parametrize(
    ("it_number", "setting", "cell"),
    _ORIGIN_CHOICE_CASES,
    ids=["sg48-choice1", "sg50-choice1"],
)
def test_origin_choice_settings_reference_intensities_match_expansion(
    it_number: int,
    setting: str,
    cell: tuple[float, float, float, float, float, float],
) -> None:
    """Origin-choice-1 reference intensities include both structure-factor components."""
    crystal = _synthetic_cif_crystal(it_number, setting, cell)
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cpu"),
        dtype=torch.float64,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    assert inputs.centrosymmetric is False
    assert inputs.asymmetric_frac_coords is not None
    coords = inputs.asymmetric_frac_coords
    reference = intensities.calculate_intensities(inputs, coords, backend="reference")
    expanded = intensities.get_symmetry_equivalent_points(
        coords, inputs.nsamples_ones, inputs.affine
    )
    oracle = intensities.intensities_from_full_cell_contents(
        expanded, inputs.hkl, inputs.prefix_full, False
    )
    assert torch.allclose(reference, oracle, atol=1e-10)


@pytest.mark.triton
@pytest.mark.parametrize(
    ("it_number", "setting", "cell"),
    _NONSTANDARD_CASES + _ORIGIN_CHOICE_CASES,
    ids=["centric-b3", "acentric-c1", "origin-choice-1-sg48", "origin-choice-1-sg50"],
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
    assert crystal.space_group is not None
    assert inputs.use_dedicated_branch is crystal.space_group.is_standard
    assert inputs.centrosymmetric is (crystal.space_group.has_origin_centered_inversion)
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


def test_resolve_space_group_parses_hermann_mauguin_setting_suffix() -> None:
    """A trailing :setting suffix resolves settings with or without an explicit IT number."""
    rhombohedral = resolve_space_group(hermann_mauguin="R -3:R")
    assert rhombohedral.int_number == 148
    assert rhombohedral.hall_number == 437
    assert rhombohedral.choice == "R"
    assert rhombohedral.is_standard is False
    hexagonal = resolve_space_group(hermann_mauguin="R -3:H")
    assert hexagonal.int_number == 148
    assert hexagonal.hall_number == 436
    assert hexagonal.choice == "H"
    assert hexagonal.is_standard is True
    short = resolve_space_group(hermann_mauguin="P 21/c:b3")
    assert short.int_number == 14
    assert short.hall_number == 83
    assert short.choice == "b3"
    assert short.is_standard is False
    merged = resolve_space_group(
        it_number=14, setting="3", hermann_mauguin="P 1 21/a 1:b3"
    )
    assert merged.hall_number == 83
    assert same_symmetry_operations(merged.symmetry_ops, short.symmetry_ops)


def test_resolve_space_group_short_symbol_with_operations_selects_setting() -> None:
    """Short H-M symbols plus explicit operations resolve both b1 and b3 settings."""
    b1_ops = tuple(
        operation.as_xyz_str()
        for operation in resolve_space_group(it_number=14, setting="b1").symmetry_ops
    )
    b3_ops = tuple(
        operation.as_xyz_str()
        for operation in resolve_space_group(it_number=14, setting="b3").symmetry_ops
    )
    b1 = resolve_space_group(hermann_mauguin="P 21/c", symmetry_operations=b1_ops)
    b3 = resolve_space_group(hermann_mauguin="P 21/c", symmetry_operations=b3_ops)
    assert b1.hall_number == 81
    assert b1.choice == "b1"
    assert b1.is_standard is True
    assert b3.hall_number == 83
    assert b3.choice == "b3"
    assert b3.is_standard is False


def test_origin_choice_inversion_uses_both_structure_factor_components() -> None:
    """Fractional inversion translation keeps both cosine and sine structure-factor terms."""
    crystal = _synthetic_cif_crystal(48, "1", (10.0, 11.0, 12.0, 90.0, 90.0, 90.0))
    resolved = crystal.space_group
    assert resolved is not None
    assert resolved.is_centrosymmetric is True
    assert resolved.has_origin_centered_inversion is False
    assert crystal.check_centre_of_symmetry() is True
    assert crystal.centrosymmetric is True
    allowed_hkl = np.asarray(
        [
            [1, 1, 1],
            [1, 1, 3],
            [1, 3, 3],
            [2, 2, 2],
            [2, 2, 0],
            [2, 2, 4],
            [1, 1, 2],
            [3, 1, 1],
        ],
        dtype=np.int64,
    )
    crystal.hkl = allowed_hkl.astype(np.float64)
    n_refl = int(allowed_hkl.shape[0])
    rng = np.random.default_rng(4801)
    crystal.intensities = rng.random(n_refl) + 0.5
    crystal.inverse_covariance_matrix = np.eye(n_refl, dtype=np.float64)
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cpu"),
        dtype=torch.float64,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    assert inputs.centrosymmetric is False
    assert inputs.use_dedicated_branch is True
    assert inputs.asymmetric_frac_coords is not None
    reference = intensities.calculate_intensities(
        inputs, inputs.asymmetric_frac_coords, backend="reference"
    )
    frac_all = np.asarray(
        [
            operation.operate(coords)
            for operation in resolved.symmetry_ops
            for coords in crystal.cif_frac_coords_no_H
        ],
        dtype=np.float64,
    )
    prefix_full = inputs.prefix_full.detach().cpu().numpy()
    hkl_columns = inputs.hkl.detach().cpu().numpy().T
    phase = 2.0 * np.pi * (hkl_columns @ frac_all.T)
    real_part = np.sum(prefix_full * np.cos(phase), axis=1)
    imaginary_part = np.sum(prefix_full * np.sin(phase), axis=1)
    expected = real_part**2 + imaginary_part**2
    got = reference[0].detach().cpu().numpy()
    assert np.allclose(got, expected, atol=1e-10)
    odd_parity = (hkl_columns.sum(axis=1) % 2) != 0
    assert np.any(odd_parity)
    assert np.any(np.abs(imaginary_part[odd_parity]) > 1e-8)
    assert not np.allclose(got[odd_parity], (real_part**2)[odd_parity], atol=1e-8)


@pytest.mark.parametrize(
    ("sg_number", "setting", "cell"),
    [
        (2, None, (7.08991, 10.59464, 19.20684, 100.1068, 93.7396, 101.5610)),
        (
            14,
            "b1",
            (17.76619, 5.33365, 18.31337, 90.0, 123.6388, 90.0),
        ),
    ],
    ids=["sg2-p-1", "sg14-p21c"],
)
def test_standard_inversion_settings_keep_origin_centered_intensity_shortcut(
    sg_number: int,
    setting: str | None,
    cell: tuple[float, float, float, float, float, float],
) -> None:
    """Standard inversion settings keep the origin-centered A² intensity shortcut."""
    resolved = resolve_space_group(it_number=sg_number, setting=setting)
    assert resolved.is_centrosymmetric is True
    assert resolved.has_origin_centered_inversion is True
    crystal = _synthetic_cif_crystal(sg_number, setting, cell)
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cpu"),
        dtype=torch.float64,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    assert inputs.centrosymmetric is True
    assert inputs.use_dedicated_branch is True


def test_all_hall_numbers_match_spglib_database_settings() -> None:
    """Every Hall number resolves to its database metadata, operations and closure."""
    first_hall_for_number: dict[int, int] = {}
    for hall in range(1, 531):
        number = int(spglib.get_spacegroup_type(hall).number)
        first_hall_for_number.setdefault(number, hall)
    for hall in range(1, 531):
        raw = spglib.get_spacegroup_type(hall)
        resolved = resolve_space_group(hall_number=hall)
        assert resolved.hall_number == hall
        assert resolved.int_number == int(raw.number)
        assert resolved.choice == str(raw.choice)
        expected_symbol = " ".join(str(raw.international_full).replace("_", "").split())
        assert resolved.symbol == expected_symbol
        assert resolved.hall_symbol == str(raw.hall_symbol)
        assert resolved.point_group == str(raw.pointgroup_international)
        assert resolved.is_standard is (hall == first_hall_for_number[int(raw.number)])
        assert same_symmetry_operations(resolved.symmetry_ops, _spglib_operations(hall))
        validate_space_group_operations(resolved.symmetry_ops)


def _compatible_lattice_for_number(int_number: int) -> Lattice:
    """Return a unit cell compatible with the standard setting of an IT number."""
    system = SpaceGroup.from_int_number(int_number).crystal_system
    if system == "triclinic":
        parameters = (9.1, 10.3, 11.7, 86.0, 97.0, 104.0)
    elif system == "monoclinic":
        parameters = (9.1, 10.3, 11.7, 90.0, 97.0, 90.0)
    elif system == "orthorhombic":
        parameters = (9.1, 10.3, 11.7, 90.0, 90.0, 90.0)
    elif system == "tetragonal":
        parameters = (9.1, 9.1, 11.7, 90.0, 90.0, 90.0)
    elif system in {"trigonal", "hexagonal"}:
        parameters = (9.1, 9.1, 11.7, 90.0, 90.0, 120.0)
    else:
        parameters = (9.1, 9.1, 9.1, 90.0, 90.0, 90.0)
    return Lattice.from_parameters(*parameters)


def test_all_international_numbers_match_pymatgen_standard_settings() -> None:
    """Every IT number resolves to pymatgen's ordered operations and a compatible cell."""
    for int_number in range(1, 231):
        resolved = resolve_space_group(it_number=int_number)
        pymatgen_group = SpaceGroup.from_int_number(int_number)
        assert resolved.int_number == int_number
        assert resolved.is_standard is True
        assert resolved.hall_number is not None
        assert same_symmetry_operations(
            resolved.symmetry_ops, pymatgen_group.symmetry_ops
        )
        expected_affines = np.asarray(
            [operation.affine_matrix for operation in pymatgen_group.symmetry_ops],
            dtype=np.float64,
        )
        assert resolved.affine_matrices.shape == expected_affines.shape
        assert np.allclose(resolved.affine_matrices, expected_affines, atol=1e-12)
        lattice = _compatible_lattice_for_number(int_number)
        with_lattice = resolve_space_group(it_number=int_number, lattice=lattice)
        assert with_lattice.hall_number == resolved.hall_number
        validate_space_group_operations(with_lattice.symmetry_ops, lattice=lattice)


@pytest.mark.parametrize("sg_number", sorted(intensities.DEDICATED_SPACE_GROUPS))
def test_dedicated_standard_settings_preserve_pymatgen_operation_order(
    sg_number: int,
) -> None:
    """Standard settings used by dedicated branches preserve pymatgen operation order."""
    resolved = resolve_space_group(it_number=sg_number)
    pymatgen_group = SpaceGroup.from_int_number(sg_number)
    expected_affines = np.asarray(
        [operation.affine_matrix for operation in pymatgen_group.symmetry_ops],
        dtype=np.float64,
    )
    assert resolved.affine_matrices.shape == expected_affines.shape
    assert np.array_equal(resolved.affine_matrices, expected_affines)
    assert [operation.as_xyz_str() for operation in resolved.symmetry_ops] == [
        operation.as_xyz_str() for operation in pymatgen_group.symmetry_ops
    ]


def test_cell_compatibility_uses_scale_normalised_tolerance() -> None:
    """A large cell with a small symmetry-breaking angle mismatch is rejected."""
    resolved = resolve_space_group(it_number=14, setting="b1")
    compatible = Lattice.from_parameters(20.0, 20.0, 20.0, 90.0, 90.0, 90.0)
    validate_cell_compatibility(resolved.symmetry_ops, compatible)
    distorted = Lattice.from_parameters(20.0, 20.0, 20.0, 90.0, 90.0, 90.05)
    with pytest.raises(ValueError, match="incompatible"):
        validate_cell_compatibility(resolved.symmetry_ops, distorted)


def test_from_dict_rejects_inconsistent_space_group_metadata() -> None:
    """Tampered serialized setting metadata cannot select an inconsistent branch."""
    resolved = resolve_space_group(it_number=14, setting="b3")
    data = resolved.as_dict()
    assert ResolvedSpaceGroup.from_dict(data) == resolved
    tampered_standard = dict(data)
    tampered_standard["is_standard"] = True
    with pytest.raises(ValueError, match="is_standard"):
        ResolvedSpaceGroup.from_dict(tampered_standard)
    tampered_number = dict(data)
    tampered_number["int_number"] = 88
    with pytest.raises(ValueError, match="int_number"):
        ResolvedSpaceGroup.from_dict(tampered_number)
    tampered_hall = dict(data)
    tampered_hall["hall_number"] = 81
    with pytest.raises(ValueError, match="Hall number"):
        ResolvedSpaceGroup.from_dict(tampered_hall)
    tampered_choice = dict(data)
    tampered_choice["choice"] = "b1"
    with pytest.raises(ValueError, match="choice"):
        ResolvedSpaceGroup.from_dict(tampered_choice)
    missing_number = dict(data)
    del missing_number["int_number"]
    with pytest.raises(ValueError, match="int_number"):
        ResolvedSpaceGroup.from_dict(missing_number)


def test_build_chisqd_inputs_defaults_to_generic_path_without_resolved_setting() -> (
    None
):
    """An unresolved crystal uses the safe generic branch and does not short-cut B."""
    crystal = _synthetic_cif_crystal(14, "b3", (10.0, 11.0, 12.0, 90.0, 105.0, 90.0))
    crystal.space_group = None
    crystal.centrosymmetric = True
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cpu"),
        dtype=torch.float64,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    assert inputs.use_dedicated_branch is False
    assert inputs.centrosymmetric is False
    with pytest.raises(ValueError, match="centrosymmetric"):
        chisqd_inputs.normalise_chisqd_inputs(
            chisqd_inputs.replace(inputs, centrosymmetric=1)  # type: ignore[arg-type]
        )
