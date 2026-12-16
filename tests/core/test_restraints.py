"""Restraint-penalty tests for distance, angle and torsion terms."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gallop.core import restraints


def _torsion_sin_cos(coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the signed torsion sine and cosine defined by four Cartesian points."""
    u1 = coords[:, 1] - coords[:, 0]
    u2 = coords[:, 2] - coords[:, 1]
    u3 = coords[:, 3] - coords[:, 2]
    n1 = torch.cross(u1, u2, dim=-1)
    n2 = torch.cross(u2, u3, dim=-1)
    n1_norm = torch.linalg.norm(n1, dim=-1)
    n2_norm = torch.linalg.norm(n2, dim=-1)
    u2_norm = torch.linalg.norm(u2, dim=-1)
    sin_phi = u2_norm * torch.sum(u1 * n2, dim=-1) / (n1_norm * n2_norm)
    cos_phi = torch.sum(n1 * n2, dim=-1) / (n1_norm * n2_norm)
    return sin_phi, cos_phi


@pytest.fixture
def _restraint_args() -> dict[str, torch.Tensor | bool]:
    """Build empty restraint tensors with identity lattice for focused tests."""
    return {
        "lattice_matrix": torch.eye(3, dtype=torch.float32),
        "d_atoms": torch.empty((0, 2), dtype=torch.long),
        "distances": torch.empty((0,), dtype=torch.float32),
        "d_weights": torch.empty((0,), dtype=torch.float32),
        "a_atoms": torch.empty((0, 4), dtype=torch.long),
        "cos_angles": torch.empty((0,), dtype=torch.float32),
        "a_weights": torch.empty((0,), dtype=torch.float32),
        "t_atoms": torch.empty((0, 4), dtype=torch.long),
        "sintorsions": torch.empty((0,), dtype=torch.float32),
        "costorsions": torch.empty((0,), dtype=torch.float32),
        "t_weights": torch.empty((0,), dtype=torch.float32),
        "restrain_d": False,
        "restrain_a": False,
        "restrain_t": False,
    }


def test_distance_penalty_matches_analytic_geometry(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """Distance penalties equal weight times squared separation error, summed over restraints."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]], dtype=torch.float32
    )
    args = dict(_restraint_args)
    args.update(
        d_atoms=torch.tensor([[0, 1], [0, 2]], dtype=torch.long),
        distances=torch.tensor([5.0, 4.0], dtype=torch.float32),
        d_weights=torch.tensor([0.5, 2.0], dtype=torch.float32),
        restrain_d=True,
    )
    penalty = restraints.get_restraint_penalties(coords, **args)
    expected = 0.5 * (5.0 - 3.0) ** 2 + 2.0 * (4.0 - 4.0) ** 2
    assert penalty.shape == (1,)
    assert torch.allclose(penalty, torch.tensor([expected]), atol=1e-6)


def test_distance_penalty_uses_lattice_matrix(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """Distance terms convert fractional coordinates to Cartesian using the lattice matrix."""
    coords = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float32)
    args = dict(_restraint_args)
    args.update(
        lattice_matrix=torch.diag(torch.tensor([2.0, 2.0, 2.0])),
        d_atoms=torch.tensor([[0, 1]], dtype=torch.long),
        distances=torch.tensor([3.0], dtype=torch.float32),
        d_weights=torch.tensor([1.0], dtype=torch.float32),
        restrain_d=True,
    )
    penalty = restraints.get_restraint_penalties(coords, **args)
    assert torch.allclose(penalty, torch.zeros(1), atol=1e-6)


def test_angle_penalty_matches_cosine_error(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """Angle penalties equal weight times squared difference between expected and actual cosines."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]],
        dtype=torch.float32,
    )
    args = dict(_restraint_args)
    args.update(
        a_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([0.0], dtype=torch.float32),
        a_weights=torch.tensor([3.0], dtype=torch.float32),
        restrain_a=True,
    )
    exact = restraints.get_restraint_penalties(coords, **args)
    assert torch.allclose(exact, torch.zeros(1), atol=1e-6)
    args["cos_angles"] = torch.tensor([1.0], dtype=torch.float32)
    mismatch = restraints.get_restraint_penalties(coords, **args)
    assert torch.allclose(mismatch, torch.tensor([3.0]), atol=1e-6)


def test_torsion_penalty_matches_sine_cosine_error(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """Torsion penalties equal weight times the squared sine/cosine embedding error."""
    coords = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]],
        dtype=torch.float32,
    )
    sin_phi, cos_phi = _torsion_sin_cos(coords)
    expected = 2.5 * ((sin_phi - 0.0) ** 2 + (cos_phi - 0.0) ** 2)
    args = dict(_restraint_args)
    args.update(
        t_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        sintorsions=torch.tensor([0.0], dtype=torch.float32),
        costorsions=torch.tensor([0.0], dtype=torch.float32),
        t_weights=torch.tensor([2.5], dtype=torch.float32),
        restrain_t=True,
    )
    penalty = restraints.get_restraint_penalties(coords, **args)
    assert torch.allclose(penalty, expected, atol=1e-5)


def test_all_flags_false_returns_zero_per_sample(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """With every restraint flag off the result is a zero vector with one entry per sample."""
    coords = torch.zeros((4, 3, 3), dtype=torch.float32)
    penalty = restraints.get_restraint_penalties(coords, **_restraint_args)
    assert penalty.shape == (4,)
    assert torch.equal(penalty, torch.zeros(4))


def test_each_flag_enables_only_its_own_restraint(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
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
    args = dict(_restraint_args)
    args.update(
        d_atoms=torch.tensor([[0, 4]], dtype=torch.long),
        distances=torch.tensor([10.0], dtype=torch.float32),
        d_weights=torch.tensor([1.0], dtype=torch.float32),
        a_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([1.0], dtype=torch.float32),
        a_weights=torch.tensor([1.0], dtype=torch.float32),
        t_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        sintorsions=torch.tensor([0.0], dtype=torch.float32),
        costorsions=torch.tensor([1.0], dtype=torch.float32),
        t_weights=torch.tensor([1.0], dtype=torch.float32),
        restrain_d=True,
    )
    distance_only = restraints.get_restraint_penalties(coords, **args)
    expected_distance = (10.0 - np.sqrt(10.0)) ** 2
    assert torch.allclose(
        distance_only, torch.tensor([expected_distance], dtype=torch.float32), atol=1e-5
    )
    args["restrain_d"] = False
    args["restrain_a"] = True
    angle_only = restraints.get_restraint_penalties(coords, **args)
    expected_angle = (1.0 + np.sqrt(0.5)) ** 2
    assert torch.allclose(
        angle_only, torch.tensor([expected_angle], dtype=torch.float32), atol=1e-5
    )


def test_empty_atom_tensors_with_true_flag_give_zero(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """A True restraint flag with no restraint rows contributes zero without raising."""
    coords = torch.rand((2, 3, 3), generator=torch.Generator().manual_seed(7))
    args = dict(_restraint_args)
    args["restrain_d"] = True
    penalty = restraints.get_restraint_penalties(coords, **args)
    assert torch.equal(penalty, torch.zeros(2))


def test_uniform_lattice_scaling_scales_distance_penalty_only(
    _restraint_args: dict[str, torch.Tensor | bool],
) -> None:
    """Angles and torsions are scale-invariant; distance penalties scale with the squared factor."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    base = dict(_restraint_args)
    base.update(
        d_atoms=torch.tensor([[0, 1]], dtype=torch.long),
        distances=torch.tensor([0.0], dtype=torch.float32),
        d_weights=torch.tensor([1.0], dtype=torch.float32),
        restrain_d=True,
    )
    doubled = dict(base, lattice_matrix=torch.eye(3) * 2.0)
    p_base = restraints.get_restraint_penalties(coords, **base)
    p_double = restraints.get_restraint_penalties(coords, **doubled)
    assert torch.allclose(p_double, 4.0 * p_base, atol=1e-5)
    angle_args = dict(_restraint_args)
    angle_args.update(
        a_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([0.5], dtype=torch.float32),
        a_weights=torch.tensor([2.0], dtype=torch.float32),
        restrain_a=True,
    )
    angle_args_2 = dict(angle_args, lattice_matrix=torch.eye(3) * 2.0)
    assert torch.allclose(
        restraints.get_restraint_penalties(coords, **angle_args),
        restraints.get_restraint_penalties(coords, **angle_args_2),
        atol=1e-6,
    )
