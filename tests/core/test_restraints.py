"""Restraint-penalty tests for distance, angle and torsion terms."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

from gallop.core import backends, restraints
from gallop.core.backends import selector


def _torsion_sin_cos(coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the signed torsion sine and cosine defined by four Cartesian points."""
    u1 = coords[:, 1] - coords[:, 0]
    u2 = coords[:, 2] - coords[:, 1]
    u3 = coords[:, 3] - coords[:, 2]
    n1 = torch.linalg.cross(u1, u2, dim=-1)
    n2 = torch.linalg.cross(u2, u3, dim=-1)
    n1_norm = torch.linalg.norm(n1, dim=-1)
    n2_norm = torch.linalg.norm(n2, dim=-1)
    u2_norm = torch.linalg.norm(u2, dim=-1)
    sin_phi = u2_norm * torch.sum(u1 * n2, dim=-1) / (n1_norm * n2_norm)
    cos_phi = torch.sum(n1 * n2, dim=-1) / (n1_norm * n2_norm)
    return sin_phi, cos_phi


def _make_bundle(
    *,
    lattice_matrix: torch.Tensor | None = None,
    distance_atoms: torch.Tensor | None = None,
    distances: torch.Tensor | None = None,
    distance_weights: torch.Tensor | None = None,
    angle_atoms: torch.Tensor | None = None,
    cos_angles: torch.Tensor | None = None,
    angle_weights: torch.Tensor | None = None,
    torsion_atoms: torch.Tensor | None = None,
    sin_torsions: torch.Tensor | None = None,
    cos_torsions: torch.Tensor | None = None,
    torsion_weights: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> restraints.RestraintInputs:
    """Build a synthetic restraint bundle with well-shaped empty defaults."""
    if lattice_matrix is not None:
        resolved_device = lattice_matrix.device
        dtype = lattice_matrix.dtype
    else:
        resolved_device = (
            torch.device("cpu") if device is None else torch.device(device)
        )
        dtype = torch.float32
    lattice = (
        torch.eye(3, device=resolved_device, dtype=dtype)
        if lattice_matrix is None
        else lattice_matrix
    )
    d_atoms = (
        torch.empty((0, 2), dtype=torch.long, device=resolved_device)
        if distance_atoms is None
        else distance_atoms
    )
    d_values = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if distances is None
        else distances
    )
    d_weights = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if distance_weights is None
        else distance_weights
    )
    a_atoms = (
        torch.empty((0, 4), dtype=torch.long, device=resolved_device)
        if angle_atoms is None
        else angle_atoms
    )
    a_values = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if cos_angles is None
        else cos_angles
    )
    a_weights = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if angle_weights is None
        else angle_weights
    )
    t_atoms = (
        torch.empty((0, 4), dtype=torch.long, device=resolved_device)
        if torsion_atoms is None
        else torsion_atoms
    )
    t_sins = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if sin_torsions is None
        else sin_torsions
    )
    t_coss = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if cos_torsions is None
        else cos_torsions
    )
    t_weights = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if torsion_weights is None
        else torsion_weights
    )
    active_types = frozenset(
        kind
        for kind, count in (
            (restraints.RestraintType.DISTANCE, int(d_atoms.shape[0])),
            (restraints.RestraintType.ANGLE, int(a_atoms.shape[0])),
            (restraints.RestraintType.TORSION, int(t_atoms.shape[0])),
        )
        if count > 0
    )
    return restraints.RestraintInputs(
        lattice_matrix=lattice,
        active_types=active_types,
        distance_atoms=d_atoms,
        distances=d_values,
        distance_weights=d_weights,
        angle_atoms=a_atoms,
        cos_angles=a_values,
        angle_weights=a_weights,
        torsion_atoms=t_atoms,
        sin_torsions=t_sins,
        cos_torsions=t_coss,
        torsion_weights=t_weights,
    )


def _empty_bundle() -> restraints.RestraintInputs:
    """Return an empty restraint bundle on the CPU with an identity lattice."""
    return _make_bundle()


def _mixed_bundle(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> restraints.RestraintInputs:
    """Return a synthetic mixed distance, angle and torsion bundle on one device."""
    lattice = torch.tensor(
        [[4.0, 0.4, 0.1], [0.2, 5.0, 0.3], [0.0, 0.1, 6.0]],
        device=device,
        dtype=dtype,
    )
    distance_atoms = torch.tensor(
        [[0, 1], [2, 3], [0, 4], [1, 5]], device=device, dtype=torch.long
    )
    angle_atoms = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 2, 4, 1]],
        device=device,
        dtype=torch.long,
    )
    torsion_atoms = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 3, 2, 5]],
        device=device,
        dtype=torch.long,
    )
    return _make_bundle(
        lattice_matrix=lattice,
        distance_atoms=distance_atoms,
        distances=torch.tensor([2.4, 3.1, 2.0, 2.8], device=device, dtype=dtype),
        distance_weights=torch.tensor(
            [0.5, 1.25, 0.75, 0.2], device=device, dtype=dtype
        ),
        angle_atoms=angle_atoms,
        cos_angles=torch.tensor([0.2, -0.3, 0.6, 0.1], device=device, dtype=dtype),
        angle_weights=torch.tensor([0.3, 0.8, 0.4, 1.2], device=device, dtype=dtype),
        torsion_atoms=torsion_atoms,
        sin_torsions=torch.tensor([0.6, -0.8, 0.5, 0.0], device=device, dtype=dtype),
        cos_torsions=torch.tensor([0.8, 0.6, -0.5, -1.0], device=device, dtype=dtype),
        torsion_weights=torch.tensor([0.2, 0.7, 0.4, 0.9], device=device, dtype=dtype),
    )


def _mixed_coordinates(
    device: torch.device, n_samples: int = 16, seed: int = 11
) -> torch.Tensor:
    """Return deterministic sample-major fractional coordinates for restraint tests."""
    base = torch.tensor(
        [
            [0.10, 0.12, 0.15],
            [0.45, 0.20, 0.18],
            [0.32, 0.62, 0.25],
            [0.70, 0.55, 0.48],
            [0.18, 0.35, 0.72],
            [0.62, 0.25, 0.85],
        ],
        dtype=torch.float32,
    )
    rng = torch.Generator().manual_seed(seed)
    noise = 0.04 * torch.randn((n_samples, 6, 3), generator=rng)
    return (base.unsqueeze(0) + noise).to(device=device)


def _weighted_errors(
    new: torch.Tensor, reference: torch.Tensor
) -> tuple[float, float, float]:
    """Return max absolute and max/mean-denominated relative errors."""
    new64 = new.detach().to(torch.float64)
    ref64 = reference.detach().to(torch.float64)
    diff = (new64 - ref64).abs()
    max_abs = float(diff.max().item())
    ref_max = max(float(ref64.abs().max().item()), 1e-30)
    ref_mean = max(float(ref64.abs().mean().item()), 1e-30)
    return max_abs, max_abs / ref_max, max_abs / ref_mean


def test_distance_penalty_matches_analytic_geometry() -> None:
    """Distance penalties equal weight times squared separation error, summed over restraints."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]], dtype=torch.float32
    )
    bundle = _make_bundle(
        distance_atoms=torch.tensor([[0, 1], [0, 2]], dtype=torch.long),
        distances=torch.tensor([5.0, 4.0], dtype=torch.float32),
        distance_weights=torch.tensor([0.5, 2.0], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, bundle, backend="reference")
    expected = 0.5 * (5.0 - 3.0) ** 2 + 2.0 * (4.0 - 4.0) ** 2
    assert penalty.shape == (1,)
    assert torch.allclose(penalty, torch.tensor([expected]), atol=1e-6)


def test_distance_penalty_uses_lattice_matrix() -> None:
    """Distance terms convert fractional coordinates to Cartesian using the lattice matrix."""
    coords = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float32)
    bundle = _make_bundle(
        lattice_matrix=torch.diag(torch.tensor([2.0, 2.0, 2.0])),
        distance_atoms=torch.tensor([[0, 1]], dtype=torch.long),
        distances=torch.tensor([3.0], dtype=torch.float32),
        distance_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, bundle, backend="reference")
    assert torch.allclose(penalty, torch.zeros(1), atol=1e-6)


def test_angle_penalty_matches_cosine_error() -> None:
    """Angle penalties equal weight times squared difference between expected and actual cosines."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]],
        dtype=torch.float32,
    )
    bundle = _make_bundle(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([0.0], dtype=torch.float32),
        angle_weights=torch.tensor([3.0], dtype=torch.float32),
    )
    exact = restraints.get_restraint_penalties(coords, bundle, backend="reference")
    assert torch.allclose(exact, torch.zeros(1), atol=1e-6)
    mismatch_bundle = replace(
        bundle, cos_angles=torch.tensor([1.0], dtype=torch.float32)
    )
    mismatch = restraints.get_restraint_penalties(
        coords, mismatch_bundle, backend="reference"
    )
    assert torch.allclose(mismatch, torch.tensor([3.0]), atol=1e-6)


def test_torsion_penalty_matches_sine_cosine_error() -> None:
    """Torsion penalties equal weight times the squared sine/cosine embedding error."""
    coords = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]],
        dtype=torch.float32,
    )
    sin_phi, cos_phi = _torsion_sin_cos(coords)
    expected = 2.5 * ((sin_phi - 0.0) ** 2 + (cos_phi - 0.0) ** 2)
    bundle = _make_bundle(
        torsion_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        sin_torsions=torch.tensor([0.0], dtype=torch.float32),
        cos_torsions=torch.tensor([0.0], dtype=torch.float32),
        torsion_weights=torch.tensor([2.5], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, bundle, backend="reference")
    assert torch.allclose(penalty, expected, atol=1e-5)


def test_empty_restraint_bundle_returns_zero_per_sample() -> None:
    """An empty bundle returns a zero vector with one entry per sample."""
    coords = torch.zeros((4, 3, 3), dtype=torch.float32)
    penalty = restraints.get_restraint_penalties(coords, _empty_bundle())
    assert penalty.shape == (4,)
    assert torch.equal(penalty, torch.zeros(4))


def test_empty_restraint_fast_path_skips_reference_and_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty bundles and empty sample batches return zeros without penalty or backend work."""

    def fail_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Fail if the reference penalty is entered on an empty fast path."""
        del args, kwargs
        raise AssertionError("reference penalty should not run for an empty bundle")

    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fail_reference)
    coords = torch.randn((5, 4, 3))
    empty_penalty = restraints.get_restraint_penalties(
        coords, _empty_bundle(), backend="reference"
    )
    assert torch.equal(empty_penalty, torch.zeros(5))
    no_samples = restraints.get_restraint_penalties(
        torch.empty((0, 4, 3)), _mixed_bundle(torch.device("cpu"))
    )
    assert no_samples.shape == (0,)


def test_restraint_bundle_reports_type_flags_and_is_frozen() -> None:
    """A mixed bundle exposes canonical type flags and rejects attribute mutation."""
    bundle = _mixed_bundle(torch.device("cpu"))
    assert bundle.has_restraints is True
    assert bundle.active_types == frozenset(
        {
            restraints.RestraintType.DISTANCE,
            restraints.RestraintType.ANGLE,
            restraints.RestraintType.TORSION,
        }
    )
    with pytest.raises(FrozenInstanceError):
        bundle.distance_atoms = torch.empty((0, 2), dtype=torch.long)


def test_restraint_bundle_validation_rejects_bad_shapes_and_flags() -> None:
    """Malformed index blocks and active-type mismatches raise field-level errors."""
    with pytest.raises(ValueError, match="distance_atoms"):
        _make_bundle(distance_atoms=torch.zeros((1, 3), dtype=torch.long))
    valid = _mixed_bundle(torch.device("cpu"))
    with pytest.raises(ValueError, match="distance_atoms"):
        replace(valid, distance_atoms=torch.zeros((4, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="active_types"):
        replace(valid, active_types=frozenset())
    with pytest.raises(ValueError, match="lattice_matrix"):
        replace(valid, lattice_matrix=torch.eye(2))


def test_each_flag_enables_only_its_own_restraint() -> None:
    """Enabling one restraint family does not apply penalties from the inactive families."""
    coords = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [3.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    distance_bundle = _make_bundle(
        distance_atoms=torch.tensor([[0, 4]], dtype=torch.long),
        distances=torch.tensor([10.0], dtype=torch.float32),
        distance_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    distance_only = restraints.get_restraint_penalties(
        coords, distance_bundle, backend="reference"
    )
    expected_distance = (10.0 - np.sqrt(10.0)) ** 2
    assert torch.allclose(
        distance_only, torch.tensor([expected_distance], dtype=torch.float32), atol=1e-5
    )
    angle_bundle = _make_bundle(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([1.0], dtype=torch.float32),
        angle_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    angle_only = restraints.get_restraint_penalties(
        coords, angle_bundle, backend="reference"
    )
    expected_angle = (1.0 + np.sqrt(0.5)) ** 2
    assert torch.allclose(
        angle_only, torch.tensor([expected_angle], dtype=torch.float32), atol=1e-5
    )


def test_uniform_lattice_scaling_scales_distance_penalty_only() -> None:
    """Angles and torsions are scale-invariant; distance penalties scale with the squared factor."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    base_distance = _make_bundle(
        distance_atoms=torch.tensor([[0, 1]], dtype=torch.long),
        distances=torch.tensor([0.0], dtype=torch.float32),
        distance_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    doubled_distance = replace(base_distance, lattice_matrix=torch.eye(3) * 2.0)
    p_base = restraints.get_restraint_penalties(
        coords, base_distance, backend="reference"
    )
    p_double = restraints.get_restraint_penalties(
        coords, doubled_distance, backend="reference"
    )
    assert torch.allclose(p_double, 4.0 * p_base, atol=1e-5)
    angle_bundle = _make_bundle(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([0.5], dtype=torch.float32),
        angle_weights=torch.tensor([2.0], dtype=torch.float32),
    )
    angle_bundle_2 = replace(angle_bundle, lattice_matrix=torch.eye(3) * 2.0)
    assert torch.allclose(
        restraints.get_restraint_penalties(coords, angle_bundle, backend="reference"),
        restraints.get_restraint_penalties(coords, angle_bundle_2, backend="reference"),
        atol=1e-6,
    )


def test_reference_penalty_matches_atom_major_layout_and_weighted_gradients() -> None:
    """The reference path accepts atom-major coordinates and returns layout-mapped weighted gradients."""
    device = torch.device("cpu")
    bundle = _mixed_bundle(device)
    coords_sample_major = _mixed_coordinates(device, n_samples=8)
    coords_atom_major = coords_sample_major.permute(1, 2, 0).contiguous()
    gradient_output = torch.linspace(-1.2, 0.9, steps=8).reshape(8)
    sample_leaf = coords_sample_major.clone().requires_grad_(True)
    atom_leaf = coords_atom_major.clone().requires_grad_(True)
    sample_penalty = restraints.get_restraint_penalties(
        sample_leaf, bundle, backend="reference"
    )
    atom_penalty = restraints.get_restraint_penalties(
        atom_leaf, bundle, coords_sample_major=False, backend="reference"
    )
    sample_grad = torch.autograd.grad(
        (sample_penalty * gradient_output).sum(), sample_leaf
    )[0]
    atom_grad = torch.autograd.grad((atom_penalty * gradient_output).sum(), atom_leaf)[
        0
    ]
    forward_errors = _weighted_errors(atom_penalty, sample_penalty)
    gradient_errors = _weighted_errors(
        atom_grad, sample_grad.permute(1, 2, 0).contiguous()
    )
    assert forward_errors[1] <= 1e-6, forward_errors
    assert gradient_errors[1] <= 1e-5, gradient_errors


@pytest.mark.parametrize("kind", ["distance", "angle", "torsion", "mixed"])
def test_reference_weighted_gradients_match_finite_differences(kind: str) -> None:
    """Reference weighted gradients match central finite differences for each restraint family."""
    device = torch.device("cpu")
    mixed = _mixed_bundle(device, dtype=torch.float64)
    if kind == "distance":
        bundle = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.DISTANCE}),
            angle_atoms=torch.empty((0, 4), dtype=torch.long),
            cos_angles=torch.empty((0,), dtype=torch.float64),
            angle_weights=torch.empty((0,), dtype=torch.float64),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long),
            sin_torsions=torch.empty((0,), dtype=torch.float64),
            cos_torsions=torch.empty((0,), dtype=torch.float64),
            torsion_weights=torch.empty((0,), dtype=torch.float64),
        )
    elif kind == "angle":
        bundle = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.ANGLE}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long),
            distances=torch.empty((0,), dtype=torch.float64),
            distance_weights=torch.empty((0,), dtype=torch.float64),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long),
            sin_torsions=torch.empty((0,), dtype=torch.float64),
            cos_torsions=torch.empty((0,), dtype=torch.float64),
            torsion_weights=torch.empty((0,), dtype=torch.float64),
        )
    elif kind == "torsion":
        bundle = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.TORSION}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long),
            distances=torch.empty((0,), dtype=torch.float64),
            distance_weights=torch.empty((0,), dtype=torch.float64),
            angle_atoms=torch.empty((0, 4), dtype=torch.long),
            cos_angles=torch.empty((0,), dtype=torch.float64),
            angle_weights=torch.empty((0,), dtype=torch.float64),
        )
    else:
        bundle = mixed
    coords = _mixed_coordinates(device, n_samples=3).to(torch.float64)
    gradient_output = torch.tensor([1.3, -0.7, 0.25], dtype=torch.float64)
    leaf = coords.clone().requires_grad_(True)
    penalty = restraints.get_restraint_penalties(leaf, bundle, backend="reference")
    analytic = torch.autograd.grad((penalty * gradient_output).sum(), leaf)[0]
    finite_difference = torch.zeros_like(coords)
    epsilon = 1e-6
    with torch.no_grad():
        for index in np.ndindex(tuple(coords.shape)):
            plus = coords.clone()
            plus[index] += epsilon
            minus = coords.clone()
            minus[index] -= epsilon
            p_plus = restraints.get_restraint_penalties(
                plus, bundle, backend="reference"
            )
            p_minus = restraints.get_restraint_penalties(
                minus, bundle, backend="reference"
            )
            finite_difference[index] = (
                (p_plus * gradient_output).sum() - (p_minus * gradient_output).sum()
            ) / (2.0 * epsilon)
    errors = _weighted_errors(analytic, finite_difference)
    assert errors[0] <= 1e-6, errors


@pytest.mark.triton
@pytest.mark.parametrize("kind", ["distance", "angle", "torsion", "mixed"])
def test_fused_matches_reference_forward_and_weighted_gradients(kind: str) -> None:
    """Fused restraint kernels match the eager reference for forward and non-uniform weighted gradients."""
    device = torch.device("cuda")
    mixed = _mixed_bundle(device)
    if kind == "distance":
        bundle = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.DISTANCE}),
            angle_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            cos_angles=torch.empty((0,), device=device),
            angle_weights=torch.empty((0,), device=device),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            sin_torsions=torch.empty((0,), device=device),
            cos_torsions=torch.empty((0,), device=device),
            torsion_weights=torch.empty((0,), device=device),
        )
    elif kind == "angle":
        bundle = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.ANGLE}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long, device=device),
            distances=torch.empty((0,), device=device),
            distance_weights=torch.empty((0,), device=device),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            sin_torsions=torch.empty((0,), device=device),
            cos_torsions=torch.empty((0,), device=device),
            torsion_weights=torch.empty((0,), device=device),
        )
    elif kind == "torsion":
        bundle = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.TORSION}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long, device=device),
            distances=torch.empty((0,), device=device),
            distance_weights=torch.empty((0,), device=device),
            angle_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            cos_angles=torch.empty((0,), device=device),
            angle_weights=torch.empty((0,), device=device),
        )
    else:
        bundle = mixed
    coords = _mixed_coordinates(device, n_samples=64)
    gradient_output = torch.linspace(-1.5, 1.1, steps=64, device=device)
    gradient_output[0] = 0.0
    reference_leaf = coords.clone().requires_grad_(True)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, bundle, backend="reference"
    )
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, bundle, backend="fused"
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, reference_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


@pytest.mark.triton
@pytest.mark.parametrize("sample_major", [True, False])
def test_fused_matches_reference_for_both_coordinate_layouts(
    sample_major: bool,
) -> None:
    """Fused kernels accept both declared coordinate layouts and map weighted gradients back."""
    device = torch.device("cuda")
    bundle = _mixed_bundle(device)
    coords_sample_major = _mixed_coordinates(device, n_samples=65)
    gradient_output = torch.linspace(-0.9, 1.4, steps=65, device=device)
    reference_leaf = coords_sample_major.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, bundle, backend="reference"
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    if sample_major:
        fused_input = coords_sample_major.clone().requires_grad_(True)
        fused_penalty = restraints.get_restraint_penalties(
            fused_input, bundle, coords_sample_major=True, backend="fused"
        )
        fused_grad = torch.autograd.grad(
            (fused_penalty * gradient_output).sum(), fused_input
        )[0]
        expected_grad = reference_grad
    else:
        coords_atom_major = coords_sample_major.permute(1, 2, 0).contiguous()
        fused_input = coords_atom_major.clone().requires_grad_(True)
        fused_penalty = restraints.get_restraint_penalties(
            fused_input,
            bundle,
            coords_sample_major=False,
            backend="fused",
            triton_block_s=32,
        )
        fused_grad = torch.autograd.grad(
            (fused_penalty * gradient_output).sum(), fused_input
        )[0]
        expected_grad = reference_grad.permute(1, 2, 0).contiguous()
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, expected_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


@pytest.mark.triton
def test_fused_handles_single_sample() -> None:
    """The fused path handles a single sample with a masked partial block."""
    device = torch.device("cuda")
    bundle = _mixed_bundle(device)
    coords = _mixed_coordinates(device, n_samples=1)
    gradient_output = torch.tensor([-1.3], device=device)
    reference_leaf = coords.clone().requires_grad_(True)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, bundle, backend="reference"
    )
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, bundle, backend="fused", triton_block_s=32
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, reference_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


def test_explicit_fused_restraint_backend_rejects_cpu_input() -> None:
    """An explicit fused request on CPU coordinates fails with a capability error."""
    bundle = _mixed_bundle(torch.device("cpu"))
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=2)
    with pytest.raises(backends.BackendUnavailableError, match="CUDA"):
        restraints.get_restraint_penalties(coords, bundle, backend="fused")


def test_restraint_selector_capability_and_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restraint capability predicates and backend resolution cover explicit and automatic modes."""
    cpu_coords = torch.zeros((2, 3, 3), dtype=torch.float32)
    assert not backends.restraint_capable(cpu_coords)
    assert "CUDA" in str(backends.restraint_unavailable_reason(cpu_coords))
    assert (
        backends.resolve_restraint_backend(None, "not CUDA")
        is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_restraint_backend("reference", None)
        is backends.Backend.REFERENCE
    )
    assert backends.resolve_restraint_backend(None, None) is backends.Backend.FUSED
    with pytest.raises(backends.BackendUnavailableError, match="not CUDA"):
        backends.resolve_restraint_backend("fused", "not CUDA")
    with pytest.raises(backends.BackendUnavailableError, match="compile"):
        backends.resolve_restraint_backend("compile", None)
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    assert backends.restraint_capable(cpu_coords)
    assert backends.restraint_unavailable_reason(cpu_coords) is None
    atom_major = torch.zeros((3, 3, 2), dtype=torch.float32)
    assert backends.restraint_capable(atom_major, coords_sample_major=False)
    assert "atom_major" not in str(
        backends.restraint_unavailable_reason(atom_major, coords_sample_major=False)
    )
    assert "coords must be" in str(
        backends.restraint_unavailable_reason(
            torch.zeros((2, 3, 4), dtype=torch.float32)
        )
    )
    assert "float32" in str(
        backends.restraint_unavailable_reason(
            torch.zeros((2, 3, 3), dtype=torch.float64)
        )
    )
