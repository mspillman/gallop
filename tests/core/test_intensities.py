"""Intensity generic symmetry-expansion physics and space-group coverage tests.

Every space group is evaluated by expanding the asymmetric unit through its
setting-aware affine matrices and computing the full-cell structure factor.
The 25-space-group parameterised check exercises the generic expansion and the
explicit expansion/full-cell composition as a self-consistency regression over
the groups that previously had dedicated International Tables branches.
Independent checks use a NumPy structure-factor oracle and a NumPy expansion
over resolved operations, including SG 88, SG 148 and non-standard settings.
"""

from __future__ import annotations

from collections.abc import Callable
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

STANDARD_SPACE_GROUP_COVERAGE = [
    1,
    2,
    3,
    4,
    5,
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
    88,
    92,
    148,
]
ADDITIONAL_SPACE_GROUP_COVERAGE = [167, 194, 225]
ALL_COVERAGE_SGS = STANDARD_SPACE_GROUP_COVERAGE + ADDITIONAL_SPACE_GROUP_COVERAGE
N_ATOMS = 3
N_SAMPLES = 2
REL_GATE = 1e-10


def _make_inputs(
    coords: torch.Tensor,
    hkl: torch.Tensor,
    full_prefix: torch.Tensor,
    affine: torch.Tensor,
    centric: bool,
) -> chisqd_inputs.ChisqdInputs:
    """Build a minimal typed input bundle for explicit intensity tensors."""
    n_samples = int(coords.shape[0])
    n_reflections = int(hkl.shape[1])
    return chisqd_inputs.ChisqdInputs(
        external=torch.zeros((n_samples, 1), dtype=coords.dtype, device=coords.device),
        internal=torch.zeros((n_samples, 1), dtype=coords.dtype, device=coords.device),
        hkl=hkl,
        prefix_full=full_prefix,
        affine=affine,
        lattice_inv=torch.eye(3, dtype=coords.dtype, device=coords.device),
        observed=torch.zeros(n_reflections, dtype=coords.dtype, device=coords.device),
        inv_cov=torch.eye(n_reflections, dtype=coords.dtype, device=coords.device),
        chisqd_scale_sum_1_1=torch.zeros(
            n_reflections, dtype=coords.dtype, device=coords.device
        ),
        centrosymmetric=centric,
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
    )


def _calc_intensities(
    coords: torch.Tensor,
    hkl: torch.Tensor,
    full_prefix: torch.Tensor,
    affine: torch.Tensor,
    centric: bool,
    backend: str = "reference",
) -> torch.Tensor:
    """Evaluate the intensity path for explicit tensors and an explicit backend."""
    return I.calculate_intensities(
        _make_inputs(coords, hkl, full_prefix, affine, centric),
        coords,
        backend=backend,
    )


def _relative_max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max|a-b| divided by max|b|."""
    scale = float(b.abs().max().item())
    return float((a - b).abs().max().item() / max(scale, 1e-30))


def _relative_mean_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max|a-b| divided by mean|b|."""
    scale = float(b.abs().mean().item())
    return float((a - b).abs().max().item() / max(scale, 1e-30))


def _nonuniform_grad_output(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return a non-uniform upstream gradient containing zero and negative entries."""
    count = int(np.prod(shape))
    values = torch.linspace(-1.0, 1.0, steps=count, dtype=dtype, device=device)
    values = values.reshape(shape).clone()
    values.view(-1)[0] = 0.0
    return values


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


def _allowed_mask(hkl: np.ndarray, space_group: Any) -> np.ndarray:
    """Non-systematically-absent reflections from the expansion over 3 seeds."""
    n_ops = len(space_group.symmetry_ops)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    centric = space_group.has_origin_centered_inversion
    affine_t = torch.from_numpy(affine.astype(np.float64))
    hkl_t = torch.from_numpy(hkl.T.astype(np.float64))
    strengths = np.zeros(len(hkl))
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        coords = rng.random((N_ATOMS, 3))
        factors = rng.random(N_ATOMS) + 0.5
        full_prefix = np.tile(np.tile(factors, n_ops), (len(hkl), 1))
        frac_all = I.get_symmetry_equivalent_points(
            torch.from_numpy(coords[None]), affine_t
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


def _sg_case(
    sg_number: int,
    hkl_pool: np.ndarray | None = None,
    *,
    setting: str | None = None,
    n_samples: int = N_SAMPLES,
    max_reflections: int | None = None,
) -> dict[str, Any]:
    """Build one synthetic structure and the full-cell prefix for a space-group setting."""
    space_group = resolve_space_group(it_number=sg_number, setting=setting)
    lattice = _compatible_lattice(space_group)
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
    if max_reflections is not None:
        hkl_pool = hkl_pool[:max_reflections]
    st.hkl = hkl_pool

    rng = np.random.default_rng(1000 + sg_number)
    frac = rng.random((N_ATOMS, 3))
    elements = ["C", "N", "O"]
    st.zmatrices = [_SyntheticZM(frac @ lattice.matrix, elements)]
    full_prefix = np.asarray(
        scattering.generate_intensity_calculation_prefix(st, just_asymmetric=False),
        dtype=np.float64,
    )

    def tensor(np_arr: Any, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Wrap an array as a torch tensor with the requested dtype."""
        return torch.as_tensor(np.asarray(np_arr), dtype=dtype)

    n_ops = len(space_group.symmetry_ops)
    coords = np.tile(frac, (n_samples, 1, 1))
    allowed = _allowed_mask(hkl_pool, space_group)
    return dict(
        sg=sg_number,
        setting=setting,
        symbol=space_group.symbol,
        structure=st,
        hkl=hkl_pool,
        coords=coords,
        full_prefix=full_prefix,
        affine=st.affine_matrices,
        n_ops=n_ops,
        allowed=allowed,
        args=(
            tensor(coords),
            tensor(hkl_pool.T),
            tensor(full_prefix),
            tensor(st.affine_matrices),
            intensity_centric,
        ),
        frac=frac,
    )


def _numpy_generic_expansion_oracle(
    coords: np.ndarray,
    hkl: np.ndarray,
    full_prefix: np.ndarray,
    affine: np.ndarray,
    centrosymmetric: bool,
) -> np.ndarray:
    """Expand resolved operations and evaluate intensities with plain NumPy.

    Args:
        coords: Asymmetric fractional coordinates of shape
            ``(n_samples, n_atoms, 3)``.
        hkl: Miller indices of shape ``(3, n_reflections)``.
        full_prefix: Full-cell scattering prefix of shape
            ``(n_reflections, n_symops * n_atoms)`` in operator-major order.
        affine: Setting-aware affine matrices of shape ``(n_symops, 4, 4)``.
        centrosymmetric: Whether the sine structure-factor sum vanishes.

    Returns:
        Intensities of shape ``(n_samples, n_reflections)``.
    """
    n_samples, n_atoms, _ = coords.shape
    n_ops = affine.shape[0]
    homogeneous = np.concatenate(
        [coords, np.ones((n_samples, n_atoms, 1), dtype=coords.dtype)], axis=-1
    )
    expanded = np.einsum("naj,oij->noai", homogeneous, affine[:, :3, :])
    cell = expanded.reshape(n_samples, n_ops * n_atoms, 3)
    phase = 2.0 * np.pi * np.einsum("ir,nai->nar", hkl, cell)
    real_part = np.einsum("ra,nar->nr", full_prefix, np.cos(phase))
    intensities = real_part**2
    if not centrosymmetric:
        imag_part = np.einsum("ra,nar->nr", full_prefix, np.sin(phase))
        intensities = intensities + imag_part**2
    return intensities


def _reference_and_expanded_full_cell(
    case: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the reference body and the explicit expansion/full-cell composition.

    Both sides use the package expansion and full-cell helpers, so this is a
    self-consistency check rather than an independent oracle.
    """
    coords, hkl, full_prefix, affine, centric = case["args"]
    reference = _calc_intensities(
        coords, hkl, full_prefix, affine, centric, backend="reference"
    )
    expanded = I.get_symmetry_equivalent_points(coords, affine)
    expanded_full_cell = I.intensities_from_full_cell_contents(
        expanded, hkl, full_prefix, centric
    )
    return reference, expanded_full_cell


@pytest.mark.parametrize("sg", ALL_COVERAGE_SGS, ids=lambda s: f"SG{s}")
def test_generic_expansion_reference_matches_expanded_full_cell_self_consistency(
    sg: int,
) -> None:
    """The reference body agrees with the explicit expansion/full-cell composition for all covered groups."""
    case = _sg_case(sg)
    reference, expanded_full_cell = _reference_and_expanded_full_cell(case)
    assert reference.shape == expanded_full_cell.shape
    assert _relative_max_error(reference, expanded_full_cell) <= REL_GATE


@pytest.mark.parametrize(
    ("sg_number", "setting"),
    [(5, None), (14, None), (48, "1"), (88, None), (148, None)],
    ids=["SG5", "SG14", "SG48-choice1", "SG88", "SG148"],
)
def test_generic_expansion_matches_independent_numpy_oracle(
    sg_number: int, setting: str | None
) -> None:
    """The reference body matches an independent NumPy expansion over resolved operations."""
    case = _sg_case(sg_number, setting=setting)
    coords, hkl, full_prefix, affine, centric = case["args"]
    reference = _calc_intensities(
        coords, hkl, full_prefix, affine, centric, backend="reference"
    )
    oracle = torch.from_numpy(
        _numpy_generic_expansion_oracle(
            case["coords"],
            case["hkl"].T,
            case["full_prefix"],
            case["affine"],
            centric,
        )
    )
    assert reference.shape == oracle.shape
    assert _relative_max_error(reference, oracle) <= REL_GATE


def test_intensity_sg5_systematic_absences_are_zero() -> None:
    """SG 5 expands symmetrically so systematically absent h+k odd reflections are zero."""
    case = _sg_case(5)
    mask = case["allowed"]
    assert mask.any()
    reference, expanded_full_cell = _reference_and_expanded_full_cell(case)
    allowed = torch.from_numpy(mask)
    assert (
        _relative_max_error(reference[:, allowed], expanded_full_cell[:, allowed])
        <= REL_GATE
    )
    forbidden = ~mask
    assert forbidden.any()
    assert (
        torch.max(torch.abs(reference[:, torch.from_numpy(forbidden)])).item() <= 1e-12
    )


@pytest.mark.triton
@pytest.mark.parametrize("sg", [5, 88, 148], ids=lambda s: f"SG{s}")
def test_fused_matches_reference_for_setting_resolved_space_groups(sg: int) -> None:
    """The fused kernel matches the generic reference for SG 5, SG 88 and SG 148."""
    case = _sg_case(sg)
    device = torch.device("cuda")
    dtype = torch.float32
    coords, hkl, full_prefix, affine, centric = (
        *(
            tensor.to(device=device, dtype=dtype).contiguous()
            for tensor in case["args"][:4]
        ),
        case["args"][4],
    )
    mask = torch.from_numpy(case["allowed"]).to(device=device)
    reference = _calc_intensities(
        coords, hkl, full_prefix, affine, centric, backend="reference"
    )
    fused = _calc_intensities(
        coords, hkl, full_prefix, affine, centric, backend="fused"
    )
    assert _relative_max_error(fused[:, mask], reference[:, mask]) <= 2e-4


@pytest.mark.parametrize("sg", [1, 2, 19, 62], ids=lambda s: f"SG{s}")
def test_symmetry_equivalent_points_match_pymatgen_operations(sg: int) -> None:
    """Symmetry expansion matches pymatgen affine operations and preserves batch rows."""
    space_group = groups.SpaceGroup.from_int_number(sg)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    rng = np.random.default_rng(7)
    frac = np.tile(rng.random((1, 2, 3)), (2, 1, 1))
    out = I.get_symmetry_equivalent_points(
        torch.from_numpy(frac), torch.from_numpy(affine)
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
    case = _sg_case(14)
    coords, hkl, full_prefix, affine, centric = [
        value.clone() if isinstance(value, torch.Tensor) else value
        for value in case["args"]
    ]
    reference = _calc_intensities(
        coords, hkl, full_prefix, affine, centric, backend="reference"
    )
    translated = coords + torch.tensor([1.0, -2.0, 3.0], dtype=coords.dtype)
    assert torch.allclose(
        _calc_intensities(
            translated, hkl, full_prefix, affine, centric, backend="reference"
        ),
        reference,
        atol=1e-10,
    )
    permutation = torch.tensor([2, 0, 1])
    permuted_coords = coords[:, permutation, :]
    n_ops = int(affine.shape[0])
    n_atoms = int(coords.shape[1])
    n_refl = int(hkl.shape[1])
    permuted_prefix = full_prefix.reshape(n_refl, n_ops, n_atoms)[
        :, :, permutation
    ].reshape(n_refl, n_ops * n_atoms)
    assert torch.allclose(
        _calc_intensities(
            permuted_coords,
            hkl,
            permuted_prefix,
            affine,
            centric,
            backend="reference",
        ),
        reference,
        atol=1e-10,
    )
    doubled = _calc_intensities(
        coords,
        hkl,
        2.0 * full_prefix,
        affine,
        centric,
        backend="reference",
    )
    assert torch.allclose(doubled, 4.0 * reference, atol=1e-10)
    single = _calc_intensities(
        coords[:1], hkl, full_prefix, affine, centric, backend="reference"
    )
    assert torch.allclose(single[0], reference[0], atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("sg_number", "setting"),
    [(14, None), (5, None), (48, "1")],
    ids=["SG14", "SG5", "SG48-choice1"],
)
def test_compile_tier_matches_reference_forward_and_weighted_gradients(
    sg_number: int,
    setting: str | None,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """Compiled forward and weighted gradients match reference for centric, acentric and origin-choice settings."""
    device = torch.device("cpu")
    case = _sg_case(sg_number, setting=setting, max_reflections=32)
    coords, hkl, full_prefix, affine, centric = [
        value.to(device=device, dtype=torch.float32).contiguous()
        if isinstance(value, torch.Tensor)
        else value
        for value in case["args"]
    ]
    expected_centric = {(14, None): True, (5, None): False, (48, "1"): False}
    assert centric is expected_centric[(sg_number, setting)]
    inputs = _make_inputs(coords, hkl, full_prefix, affine, centric)
    monkeypatch.setattr(I, "_compiled_intensities", None)
    monkeypatch.setattr(I, "_compiled_mode", None)
    monkeypatch.setattr(I, "_compile_warmed", False)
    monkeypatch.setattr(I, "_compile_disabled", False)

    compile_leaf = coords.detach().clone().requires_grad_(True)
    reference_leaf = coords.detach().clone().requires_grad_(True)
    compiled = I.calculate_intensities(inputs, compile_leaf, backend="compile")
    reference = I.calculate_intensities(inputs, reference_leaf, backend="reference")
    assert not I.compilation_disabled()
    assert compiled.requires_grad
    forward_max_error = _relative_max_error(compiled, reference)
    forward_mean_error = _relative_mean_error(compiled, reference)
    assert forward_max_error <= 2e-4, (
        f"forward error max|ref|={forward_max_error:.3e}, "
        f"mean|ref|={forward_mean_error:.3e}"
    )

    grad_out = _nonuniform_grad_output(
        tuple(compiled.shape), compiled.dtype, compiled.device
    )
    assert bool((grad_out == 0).any().item())
    assert bool((grad_out < 0).any().item())
    compiled_grad = torch.autograd.grad((compiled * grad_out).sum(), compile_leaf)[0]
    reference_grad = torch.autograd.grad((reference * grad_out).sum(), reference_leaf)[
        0
    ]
    gradient_max_error = _relative_max_error(compiled_grad, reference_grad)
    gradient_mean_error = _relative_mean_error(compiled_grad, reference_grad)
    assert gradient_max_error <= 1e-5, (
        f"gradient error max|ref|={gradient_max_error:.3e}, "
        f"mean|ref|={gradient_mean_error:.3e}"
    )
    record_property("compile_forward_rel_error_max_ref", forward_max_error)
    record_property("compile_forward_rel_error_mean_ref", forward_mean_error)
    record_property("compile_gradient_rel_error_max_ref", gradient_max_error)
    record_property("compile_gradient_rel_error_mean_ref", gradient_mean_error)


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
    coords, hkl, full_prefix, affine, centric = case["args"]
    out = _calc_intensities(
        coords,
        hkl,
        torch.zeros_like(full_prefix),
        affine,
        centric,
        backend="reference",
    )
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize(
    "scale", [1e-9, 1e4], ids=["tiny-scattering-vector", "large-scattering-vector"]
)
def test_calculate_intensities_extreme_reflection_magnitudes_match_oracle(
    scale: float,
) -> None:
    """Very small and large reflection vectors give finite intensities matching the NumPy oracle."""
    case = _sg_case(1, max_reflections=16, n_samples=2)
    coords, hkl, full_prefix, affine, centric = case["args"]
    hkl_scaled = (hkl * scale).clone()
    out = _calc_intensities(
        coords, hkl_scaled, full_prefix, affine, centric, backend="reference"
    )
    assert out.shape == (2, int(hkl.shape[1]))
    assert torch.isfinite(out).all()
    oracle = torch.from_numpy(
        _numpy_generic_expansion_oracle(
            case["coords"],
            hkl_scaled.numpy(),
            case["full_prefix"],
            case["affine"],
            centric,
        )
    )
    assert _relative_max_error(out, oracle) <= 1e-8
    if scale < 1.0:
        coherent = (full_prefix.sum(dim=1) ** 2).reshape(1, -1).expand_as(out)
        assert torch.allclose(out, coherent, rtol=1e-8, atol=1e-8)


def test_calculate_intensities_zero_samples_returns_empty_tensor() -> None:
    """Zero samples produce an empty (0, n_reflections) tensor without error."""
    case = _sg_case(14, n_samples=0, max_reflections=8)
    coords, hkl, full_prefix, affine, centric = case["args"]
    assert coords.shape == (0, N_ATOMS, 3)
    inputs = _make_inputs(coords, hkl, full_prefix, affine, centric)
    assert inputs.n_samples == 0
    out = I.calculate_intensities(inputs, coords, backend="reference")
    assert out.shape == (0, int(hkl.shape[1]))
    assert out.numel() == 0
    assert out.dtype == coords.dtype
