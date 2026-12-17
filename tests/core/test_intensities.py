"""Intensity space-group oracle and known-discrepancy pins.

The generic symmetry-expansion fallback is the oracle for the hard-coded
International Tables branches. Allowed reflections are derived from the
fallback over three random coordinate sets (hand-written parity rules are
incomplete). The 19 branches that agree exactly are tested for equality; SG 5,
SG 88 and SG 148 are pinned as characterisation/known-discrepancy tests.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pytest
import torch
from pymatgen.core import Lattice
from pymatgen.symmetry import groups

from gallop.core.space_group import ResolvedSpaceGroup, resolve_space_group

import gallop.core.intensities as I
import gallop.core.scattering as scattering
import gallop.core.chisqd_inputs as chisqd_inputs

VERIFIED_EQUAL_SGS = [
    1,
    2,
    3,
    4,
    7,
    9,
    11,
    12,
    13,
    14,
    15,
    18,
    19,
    29,
    33,
    60,
    61,
    62,
    92,
]
FALLBACK_ONLY_SGS = [167, 194, 225]
N_ATOMS = 3
N_SAMPLES = 2
REL_GATE = 1e-10


def _calc_intensities(
    coords: torch.Tensor,
    hkl: torch.Tensor,
    full_prefix: torch.Tensor,
    asym_prefix: torch.Tensor | None,
    ones: torch.Tensor,
    affine: torch.Tensor,
    centric: bool,
    sg: int,
) -> torch.Tensor:
    """Evaluate the reference intensity path for explicit tensors."""
    inputs = chisqd_inputs.ChisqdInputs(
        external=torch.zeros((1, 1), dtype=coords.dtype),
        internal=torch.zeros((1, 1), dtype=coords.dtype),
        hkl=hkl,
        prefix_full=full_prefix,
        prefix_asym=asym_prefix,
        affine=affine,
        lattice_inv=torch.eye(3, dtype=coords.dtype),
        observed=torch.zeros(int(hkl.shape[1]), dtype=coords.dtype),
        inv_cov=torch.eye(int(hkl.shape[1]), dtype=coords.dtype),
        chisqd_scale_sum_1_1=torch.zeros(int(hkl.shape[1]), dtype=coords.dtype),
        centrosymmetric=centric,
        space_group_number=sg,
        nsamples_ones=ones,
        position=(),
        rotation=(),
        torsion=(),
        initial_D2=(),
        zmatrices_degrees_of_freedom=(),
        bond_connection=(),
        angle_connection=(),
        torsion_connection=(),
        torsion_refinable_indices=(),
        init_cart_coords=(),
        use_dedicated_branch=True,
    )
    return I.calculate_intensities(inputs, coords, backend="reference")


def test_dedicated_space_group_table_matches_branch_chain() -> None:
    """The compile-tier set is derived from the single dedicated-branch table."""
    import ast
    from pathlib import Path

    source = Path(I.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    body = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_calculate_intensities_body"
    )
    branch_sgs: set[int] = set()
    for node in ast.walk(body):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            continue
        if not isinstance(test.left, ast.Name) or test.left.id != "space_group_number":
            continue
        if not isinstance(test.ops[0], ast.Eq) or len(test.comparators) != 1:
            continue
        comparator = test.comparators[0]
        if isinstance(comparator, ast.Constant) and isinstance(comparator.value, int):
            branch_sgs.add(int(comparator.value))
    assert branch_sgs == set(I.DEDICATED_SPACE_GROUPS)
    assert I._COMPILED_SGS == I.DEDICATED_SPACE_GROUPS


def _relative_max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max|a-b| divided by max|b|."""
    scale = float(b.abs().max().item())
    return float((a - b).abs().max().item() / max(scale, 1e-30))


def _compatible_lattice(space_group: ResolvedSpaceGroup) -> Lattice:
    """Return a unit cell whose metric is compatible with the resolved setting."""
    system = groups.SpaceGroup.from_int_number(space_group.int_number).crystal_system
    if system == "triclinic":
        return Lattice.from_parameters(9.1, 10.3, 11.7, 86.0, 97.0, 104.0)
    if system == "monoclinic":
        axis = space_group.choice[:1] if space_group.choice else "b"
        if axis == "a":
            angles = (97.0, 90.0, 90.0)
        elif axis == "c":
            angles = (90.0, 90.0, 97.0)
        else:
            angles = (90.0, 97.0, 90.0)
        return Lattice.from_parameters(9.1, 10.3, 11.7, *angles)
    if system == "orthorhombic":
        return Lattice.from_parameters(9.1, 10.3, 11.7, 90.0, 90.0, 90.0)
    if system == "tetragonal":
        return Lattice.from_parameters(9.1, 9.1, 11.7, 90.0, 90.0, 90.0)
    if system == "trigonal":
        if space_group.choice == "R":
            return Lattice.from_parameters(9.1, 9.1, 9.1, 97.0, 97.0, 97.0)
        return Lattice.from_parameters(9.1, 9.1, 11.7, 90.0, 90.0, 120.0)
    if system == "hexagonal":
        return Lattice.from_parameters(9.1, 9.1, 11.7, 90.0, 90.0, 120.0)
    return Lattice.from_parameters(9.1, 9.1, 9.1, 90.0, 90.0, 90.0)


def _allowed_mask(sg_number: int, hkl: np.ndarray, space_group: Any) -> np.ndarray:
    """Non-systematically-absent reflections from the fallback over 3 seeds."""
    n_ops = len(space_group.symmetry_ops)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    centric = space_group.has_origin_centered_inversion
    ones = torch.ones((1, N_ATOMS, 1), dtype=torch.float64)
    affine_t = torch.from_numpy(affine.astype(np.float64))
    hkl_t = torch.from_numpy(hkl.T.astype(np.float64))
    strengths = np.zeros(len(hkl))
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        coords = rng.random((N_ATOMS, 3))
        factors = rng.random(N_ATOMS) + 0.5
        full_prefix = np.tile(np.tile(factors, n_ops), (len(hkl), 1))
        frac_all = I.get_symmetry_equivalent_points(
            torch.from_numpy(coords[None]), ones, affine_t
        )
        vals = I.intensities_from_full_cell_contents(
            frac_all, hkl_t, torch.from_numpy(full_prefix.astype(np.float64)), centric
        )
        strengths = np.maximum(strengths, vals.detach().numpy().reshape(-1)[: len(hkl)])
    return strengths > 1e-8 * (strengths.max() or 1.0)


class _SyntheticZM:
    """Minimal Z-matrix-like carrier for structure-prefix generation (no H)."""

    def __init__(self, cartesian: np.ndarray, elements: list[str]) -> None:
        """Store minimal Z-matrix attributes needed for prefix generation."""
        self.initial_cartesian_no_H = np.asarray(cartesian, dtype=float)
        self.elements_no_H = np.asarray(elements)
        self.n_H_connected = np.zeros(len(elements), dtype=int)
        self.occus_no_H = np.ones(len(elements), dtype=float)


def _sg_case(sg_number: int, hkl_pool: np.ndarray | None = None) -> dict:
    """Build one synthetic structure and both prefixes for a space group."""
    space_group = resolve_space_group(it_number=sg_number)
    lattice = _compatible_lattice(space_group)
    # Use the real Crystal methods that generate the prefixes.
    from gallop.core.crystal import Crystal

    st = Crystal(name=f"Synthetic SG{sg_number}", ignore_H_atoms=True)
    st.lattice = lattice
    st.space_group = space_group
    st.sg_number = sg_number
    st.centrosymmetric = st.check_centre_of_symmetry()
    st.affine_matrices = st.get_affine_matrices()
    intensity_centric = space_group.has_origin_centered_inversion

    if hkl_pool is None:
        rng_hkl = np.random.default_rng(2024 + sg_number)
        hkl_pool = rng_hkl.integers(-6, 7, size=(500, 3)).astype(float)
        hkl_pool = hkl_pool[~np.all(hkl_pool == 0, axis=1)]
    st.hkl = hkl_pool

    rng = np.random.default_rng(1000 + sg_number)
    frac = rng.random((N_ATOMS, 3))
    elements = ["C", "N", "O"]
    st.zmatrices = [_SyntheticZM(frac @ lattice.matrix, elements)]
    full_prefix = np.asarray(
        scattering.generate_intensity_calculation_prefix(st, just_asymmetric=False),
        dtype=np.float64,
    )
    asym_prefix = np.asarray(
        scattering.generate_intensity_calculation_prefix(st, just_asymmetric=True),
        dtype=np.float64,
    )

    def tensor(np_arr: Any, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Wrap an array as a torch tensor with the requested dtype."""
        return torch.as_tensor(np.asarray(np_arr), dtype=dtype)

    n_ops = len(space_group.symmetry_ops)
    coords = np.tile(frac, (N_SAMPLES, 1, 1))
    ones = np.ones((N_SAMPLES, N_ATOMS, 1), dtype=np.float64)
    allowed = _allowed_mask(sg_number, hkl_pool, space_group)
    return dict(
        sg=sg_number,
        symbol=space_group.symbol,
        structure=st,
        hkl=hkl_pool,
        coords=coords,
        n_ops=n_ops,
        allowed=allowed,
        args=(
            tensor(coords),
            tensor(hkl_pool.T),
            tensor(full_prefix),
            tensor(asym_prefix),
            tensor(ones),
            tensor(st.affine_matrices),
            intensity_centric,
            sg_number,
        ),
        full_prefix=full_prefix,
        asym_prefix=asym_prefix,
        frac=frac,
    )


def _branch_and_fallback(case: dict) -> tuple[Any, Any]:
    """Evaluate the dedicated branch and generic fallback for one space-group case."""
    branch = _calc_intensities(*case["args"])
    fallback = I.intensities_from_full_cell_contents(
        I.get_symmetry_equivalent_points(
            case["args"][0], case["args"][4], case["args"][5]
        ),
        case["args"][1],
        case["args"][2],
        case["args"][6],
    )
    return branch, fallback


@pytest.mark.parametrize("sg", VERIFIED_EQUAL_SGS, ids=lambda s: f"SG{s}")
def test_intensity_branch_matches_fallback_on_allowed_reflections(sg: int) -> None:
    """The hard-coded branch equals the generic fallback on allowed reflections."""
    case = _sg_case(sg)
    mask = case["allowed"]
    assert mask.any()
    branch, fallback = _branch_and_fallback(case)
    b = branch[:, torch.from_numpy(mask)]
    f = fallback[:, torch.from_numpy(mask)]
    assert _relative_max_error(b, f) <= REL_GATE


@pytest.mark.parametrize("sg", FALLBACK_ONLY_SGS, ids=lambda s: f"SG{s}")
def test_fallback_only_space_groups_match_reference(sg: int) -> None:
    """Space groups without a dedicated branch use the generic fallback."""
    case = _sg_case(sg)
    branch, fallback = _branch_and_fallback(case)
    assert _relative_max_error(branch, fallback) <= REL_GATE


def test_intensity_sg5_allowed_reflections_match_fallback() -> None:
    """SG 5 agrees with the fallback on allowed h+k even reflections."""
    case = _sg_case(5)
    mask = case["allowed"]
    assert mask.any()
    branch, fallback = _branch_and_fallback(case)
    assert (
        _relative_max_error(
            branch[:, torch.from_numpy(mask)], fallback[:, torch.from_numpy(mask)]
        )
        <= REL_GATE
    )


@pytest.mark.xfail(
    reason="SG 5 (C2) branch returns non-zero on systematically absent h+k odd reflections",
    strict=True,
)
@pytest.mark.xfail_bug
def test_intensity_sg5_forbidden_reflections_are_zero() -> None:
    """The intended behaviour is zero intensity on systematically absent reflections."""
    case = _sg_case(5)
    forbidden = ~case["allowed"]
    assert forbidden.any()
    branch, _fallback = _branch_and_fallback(case)
    assert torch.max(torch.abs(branch[:, torch.from_numpy(forbidden)])) <= 1e-12


@pytest.mark.characterisation
def test_intensity_sg5_characterises_nonzero_forbidden_reflections() -> None:
    """Record the current SG 5 systematic-absence leakage."""
    case = _sg_case(5)
    forbidden = ~case["allowed"]
    assert forbidden.any()
    branch, fallback = _branch_and_fallback(case)
    b_forbidden = branch[:, torch.from_numpy(forbidden)]
    f_forbidden = fallback[:, torch.from_numpy(forbidden)]
    assert torch.max(torch.abs(f_forbidden)) <= 1e-12
    assert torch.max(torch.abs(b_forbidden)) > 1e-3


@pytest.mark.characterisation
def test_intensity_sg88_characterises_disagreement_on_allowed_reflections() -> None:
    """Pin the current SG 88 disagreement on allowed reflections without asserting equality."""
    case = _sg_case(88)
    mask = case["allowed"]
    assert mask.any()
    branch, fallback = _branch_and_fallback(case)
    b = branch[:, torch.from_numpy(mask)]
    f = fallback[:, torch.from_numpy(mask)]
    max_abs = float((b - f).abs().max().item())
    scale = float(f.abs().max().item())
    assert scale > 0.0 and max_abs > 0.5 * scale  # rel. dev ~1, not a typo
    assert _relative_max_error(b, f) > 0.5


@pytest.mark.characterisation
def test_intensity_sg148_characterises_rhombohedral_setting_mismatch() -> None:
    """SG 148 branch uses rhombohedral coordinates while the fallback uses hexagonal."""
    case = _sg_case(148)
    mask = case["allowed"]
    assert mask.any()
    branch, fallback = _branch_and_fallback(case)
    b = branch[:, torch.from_numpy(mask)]
    f = fallback[:, torch.from_numpy(mask)]
    assert _relative_max_error(b, f) > 0.5

    # The commented-out hexagonal expression in intensities.py still does not
    # reproduce the fallback - it is not a verified drop-in fix.
    hkl = case["hkl"][mask]
    h, k, l = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    x, y, z = case["frac"][:, 0], case["frac"][:, 1], case["frac"][:, 2]
    i_index = -1.0 * (h + k)
    chkl = np.cos(2.0 * np.pi * (k + l - h) / 3.0)[:, None]
    hxkylz = 2.0 * np.pi * (h[:, None] * x + k[:, None] * y + l[:, None] * z)
    kxiyhz = 2.0 * np.pi * (k[:, None] * x + i_index[:, None] * y + l[:, None] * z)
    ixhylz = 2.0 * np.pi * (i_index[:, None] * x + h[:, None] * y + l[:, None] * z)
    a_term = 2.0 * (1.0 + 2.0 * chkl) * np.cos(hxkylz) * np.cos(kxiyhz) * np.cos(ixhylz)
    hex_int = (np.einsum("pa,pa->p", case["asym_prefix"][mask], a_term)) ** 2
    hex_t = torch.from_numpy(hex_int.astype(np.float64))
    assert _relative_max_error(hex_t, f[0].to(torch.float64)) > 0.1


@pytest.mark.parametrize("sg", [1, 2, 19, 62], ids=lambda s: f"SG{s}")
def test_symmetry_equivalent_points_match_pymatgen_operations(sg: int) -> None:
    """Symmetry expansion matches pymatgen affine operations and preserves batch rows."""
    space_group = groups.SpaceGroup.from_int_number(sg)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    rng = np.random.default_rng(7)
    frac = np.tile(rng.random((1, 2, 3)), (2, 1, 1))
    ones = np.ones((2, 2, 1))
    out = I.get_symmetry_equivalent_points(
        torch.from_numpy(frac), torch.from_numpy(ones), torch.from_numpy(affine)
    ).numpy()
    expected = np.empty((2, len(affine), 2, 3))
    for op_index, matrix in enumerate(affine):
        for atom_index in range(2):
            for sample_index in range(2):
                point = np.append(frac[sample_index, atom_index], 1.0)
                expected[sample_index, op_index, atom_index] = (matrix @ point)[:3]
    expected = expected.reshape(2, len(affine) * 2, 3)
    assert out.shape == (2, len(affine) * 2, 3)
    assert np.allclose(out, expected, atol=1e-12)
    assert np.allclose(out[0], out[1], atol=1e-12)
    if sg == 1:
        assert np.allclose(out, frac.reshape(2, 2, 3), atol=1e-12)
    if sg == 2:
        for point in frac[0]:
            assert any(np.allclose(row, point, atol=1e-12) for row in out[0])
            assert any(np.allclose(row, -point, atol=1e-12) for row in out[0])


@pytest.mark.parametrize("centrosymmetric", [False, True])
def test_full_cell_intensities_match_numpy_structure_factor(
    centrosymmetric: bool,
) -> None:
    """Full-cell intensities equal an independent NumPy structure-factor calculation."""
    rng = np.random.default_rng(31)
    frac_all = rng.random((2, 3, 3))
    hkl = rng.integers(-4, 5, size=(3, 7)).astype(float)
    prefix = rng.random((7, 3)) + 0.5
    out = I.intensities_from_full_cell_contents(
        torch.from_numpy(frac_all),
        torch.from_numpy(hkl),
        torch.from_numpy(prefix),
        centrosymmetric,
    ).numpy()
    phase = 2.0 * np.pi * np.einsum("jr,kaj->kra", hkl, frac_all)
    real_part = np.einsum("ra,kra->kr", prefix, np.cos(phase)) ** 2
    if centrosymmetric:
        expected = real_part
    else:
        expected = real_part + np.einsum("ra,kra->kr", prefix, np.sin(phase)) ** 2
    assert out.shape == (2, 7)
    assert np.allclose(out, expected, atol=1e-10)


def test_calculate_intensities_physical_invariances() -> None:
    """Translation, atom permutation and occupancy scaling transform intensities as expected."""
    case = _sg_case(1)
    coords, hkl, full_prefix, asym_prefix, ones, affine, centric, sg = [
        value.clone() if isinstance(value, torch.Tensor) else value
        for value in case["args"]
    ]
    reference = _calc_intensities(
        coords, hkl, full_prefix, asym_prefix, ones, affine, centric, sg
    )
    translated = coords + torch.tensor([1.0, -2.0, 3.0], dtype=coords.dtype)
    assert torch.allclose(
        _calc_intensities(
            translated, hkl, full_prefix, asym_prefix, ones, affine, centric, sg
        ),
        reference,
        atol=1e-10,
    )
    permutation = torch.tensor([2, 0, 1])
    permuted_coords = coords[:, permutation, :]
    permuted_asym = asym_prefix[:, permutation]
    assert torch.allclose(
        _calc_intensities(
            permuted_coords, hkl, full_prefix, permuted_asym, ones, affine, centric, sg
        ),
        reference,
        atol=1e-10,
    )
    doubled = _calc_intensities(
        coords, hkl, 2.0 * full_prefix, 2.0 * asym_prefix, ones, affine, centric, sg
    )
    assert torch.allclose(doubled, 4.0 * reference, atol=1e-10)
    single = _calc_intensities(
        coords[:1], hkl, full_prefix, asym_prefix, ones[:1], affine, centric, sg
    )
    assert torch.allclose(single[0], reference[0], atol=1e-10)


def test_unknown_space_group_number_uses_generic_fallback() -> None:
    """An unknown space-group number dispatches through the affine symmetry fallback."""
    case = _sg_case(1)
    coords, hkl, full_prefix, asym_prefix, ones, affine, centric, _sg = case["args"]
    out = _calc_intensities(
        coords, hkl, full_prefix, asym_prefix, ones, affine, centric, 999
    )
    full_cell = I.get_symmetry_equivalent_points(coords, ones, affine)
    expected = I.intensities_from_full_cell_contents(
        full_cell, hkl, full_prefix, centric
    )
    assert torch.allclose(out, expected, atol=1e-10)


def test_apply_md_po_correction_factor_one_is_noop_and_zero_factor_is_finite() -> None:
    """A unit preferred-orientation factor leaves intensities unchanged; zero factor stays finite."""
    intensities = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float64)
    theta = torch.tensor([0.2, 0.7, 1.3], dtype=torch.float64)
    cos_p, sin_p = torch.cos(theta), torch.sin(theta)
    unchanged = I.apply_MD_PO_correction(
        intensities, cos_p, sin_p, torch.ones_like(cos_p)
    )
    assert unchanged.shape == intensities.shape
    assert torch.allclose(unchanged, intensities, atol=1e-10)
    zero_factor = I.apply_MD_PO_correction(
        intensities, cos_p, sin_p, torch.zeros_like(cos_p)
    )
    assert torch.isfinite(zero_factor).all()
    assert (zero_factor > 0).all()


def test_calculate_intensities_zero_scattering_prefix_is_zero() -> None:
    """A zero scattering prefix yields zero intensities."""
    case = _sg_case(1)
    coords, hkl, full_prefix, asym_prefix, ones, affine, centric, sg = case["args"]
    zero_prefix = torch.zeros_like(asym_prefix)
    out = _calc_intensities(
        coords,
        hkl,
        torch.zeros_like(full_prefix),
        zero_prefix,
        ones,
        affine,
        centric,
        sg,
    )
    assert torch.equal(out, torch.zeros_like(out))
