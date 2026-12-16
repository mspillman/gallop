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

import gallop.intensities as I

LAUE = ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm",
        "m-3", "m-3m"]
VERIFIED_EQUAL_SGS = [1, 2, 3, 4, 7, 9, 11, 12, 13, 14, 15, 18, 19, 29, 33,
                      60, 61, 62, 92]
FALLBACK_ONLY_SGS = [167, 194, 225]
N_ATOMS = 3
N_SAMPLES = 2
REL_GATE = 1e-10


@pytest.fixture(autouse=True)
def _branch_dispatch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the reference branch body; do not route through compile/Triton."""
    monkeypatch.setenv("GALLOP_COMPILE_INTENSITIES", "0")
    monkeypatch.setenv("GALLOP_TRITON_INTENSITIES", "0")


def _relative_max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max|a-b| divided by max|b|."""
    scale = float(b.abs().max().item())
    return float((a - b).abs().max().item() / max(scale, 1e-30))


def _allowed_mask(sg_number: int, hkl: np.ndarray, space_group: Any) -> np.ndarray:
    """Non-systematically-absent reflections from the fallback over 3 seeds."""
    n_ops = len(space_group.symmetry_ops)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    centric = space_group.point_group in LAUE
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
            torch.from_numpy(coords[None]), ones, affine_t)
        vals = I.intensities_from_full_cell_contents(
            frac_all, hkl_t, torch.from_numpy(full_prefix.astype(np.float64)),
            centric)
        strengths = np.maximum(strengths,
                               vals.detach().numpy().reshape(-1)[:len(hkl)])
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
    space_group = groups.SpaceGroup.from_int_number(sg_number)
    lattice = Lattice.from_parameters(9.1, 10.3, 11.7, 86.0, 97.0, 104.0)
    # Use the real Structure methods that generate the prefixes.
    from gallop.structure import Structure
    st = Structure(name=f"Synthetic SG{sg_number}", ignore_H_atoms=True)
    st.lattice = lattice
    st.space_group = space_group
    st.sg_number = sg_number
    st.centrosymmetric = st.check_centre_of_symmetry()
    st.affine_matrices = st.get_affine_matrices()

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
        st.generate_intensity_calculation_prefix(just_asymmetric=False),
        dtype=np.float64)
    asym_prefix = np.asarray(
        st.generate_intensity_calculation_prefix(just_asymmetric=True),
        dtype=np.float64)

    def tensor(np_arr: Any, dtype: torch.dtype=torch.float64) -> torch.Tensor:
        """Wrap an array as a torch tensor with the requested dtype."""
        return torch.as_tensor(np.asarray(np_arr), dtype=dtype)

    n_ops = len(space_group.symmetry_ops)
    coords = np.tile(frac, (N_SAMPLES, 1, 1))
    ones = np.ones((N_SAMPLES, N_ATOMS, 1), dtype=np.float64)
    allowed = _allowed_mask(sg_number, hkl_pool, space_group)
    return dict(
        sg=sg_number, symbol=space_group.symbol, structure=st,
        hkl=hkl_pool, coords=coords, n_ops=n_ops, allowed=allowed,
        args=(tensor(coords), tensor(hkl_pool.T), tensor(full_prefix),
              tensor(asym_prefix), tensor(ones), tensor(st.affine_matrices),
              st.centrosymmetric, sg_number),
        full_prefix=full_prefix, asym_prefix=asym_prefix, frac=frac,
    )


def _branch_and_fallback(case: dict) -> tuple[Any, Any]:
    """Evaluate the dedicated branch and generic fallback for one space-group case."""
    branch = I.calculate_intensities(*case["args"])
    fallback = I.intensities_from_full_cell_contents(
        I.get_symmetry_equivalent_points(
            case["args"][0], case["args"][4], case["args"][5]),
        case["args"][1], case["args"][2], case["args"][6])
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
    assert _relative_max_error(branch[:, torch.from_numpy(mask)],
                               fallback[:, torch.from_numpy(mask)]) <= REL_GATE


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
    assert scale > 0.0 and max_abs > 0.5 * scale   # rel. dev ~1, not a typo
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
