"""Geometry-kernel tests for D2 modification, NeRF conversion, rotations and rigid transforms."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from gallop import zm_to_cart
from gallop.z_matrix import Z_matrix


def test_modify_d2_scales_refinable_torsion_columns() -> None:
    """Only refinable atoms have their cosine/sine D2 columns scaled by cos and sin of torsion."""
    d2 = torch.tensor(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]] * 2,
        dtype=torch.float32,
    )
    torsions = torch.tensor([[0.4, -0.7], [0.4, -0.7]], dtype=torch.float32)
    indices = torch.tensor([0, 2], dtype=torch.long)
    modified = zm_to_cart.modify_D2(torsions, d2, indices)
    assert modified.shape == d2.shape
    cos_phi, sin_phi = torch.cos(torsions), torch.sin(torsions)
    assert torch.allclose(modified[:, 0, 1], d2[:, 0, 1] * cos_phi[:, 0])
    assert torch.allclose(modified[:, 0, 2], d2[:, 0, 2] * sin_phi[:, 0])
    assert torch.allclose(modified[:, 2, 1], d2[:, 2, 1] * cos_phi[:, 1])
    assert torch.allclose(modified[:, 2, 2], d2[:, 2, 2] * sin_phi[:, 1])
    assert torch.equal(modified[:, 1, :], d2[:, 1, :])


def test_torch_zm_to_cart_matches_numpy_reference(data_dir: Path) -> None:
    """The batched Torch NeRF conversion reproduces the NumPy Z-matrix Cartesian coordinates."""
    z = Z_matrix(str(data_dir / "FOGVIG03_1.zmatrix"))
    refinable = torch.tensor(z.torsion_refinable_indices_no_H, dtype=torch.long)
    initial_d2 = torch.tensor(z.initial_D2_no_H, dtype=torch.float32)
    d2_batch = initial_d2.unsqueeze(0).repeat(2, 1, 1)
    torsions = torch.tensor(
        z.coords_radians_no_H[:, 2][z.torsion_refinable_indices_no_H],
        dtype=torch.float32,
    ).reshape(1, -1).repeat(2, 1)
    out = zm_to_cart.zm_to_cart(
        torsions, d2_batch,
        torch.tensor(z.bond_connection_no_H, dtype=torch.long),
        torch.tensor(z.angle_connection_no_H, dtype=torch.long),
        torch.tensor(z.torsion_connection_no_H, dtype=torch.long),
        refinable,
    )
    assert out.shape == (2, 20, 3)
    assert torch.allclose(out[0], out[1])
    assert np.abs(out[0].numpy() - z.initial_cartesian_no_H).max() < 1e-5


def _descendants(z: Z_matrix, root: int) -> set[int]:
    """Return the atom and every atom whose connection chain depends on it."""
    affected = {root}
    changed = True
    while changed:
        changed = False
        for i in range(3, len(z.elements_no_H)):
            parents = {
                int(z.bond_connection_no_H[i]),
                int(z.angle_connection_no_H[i]),
                int(z.torsion_connection_no_H[i]),
            }
            if i not in affected and parents & affected:
                affected.add(i)
                changed = True
    return affected


def test_changing_one_torsion_changes_only_dependent_atoms(data_dir: Path) -> None:
    """Changing one refinable torsion leaves atoms outside its dependency chain unchanged."""
    z = Z_matrix(str(data_dir / "FOGVIG03_1.zmatrix"))
    refinable = torch.tensor(z.torsion_refinable_indices_no_H, dtype=torch.long)
    d2 = torch.tensor(z.initial_D2_no_H, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    base_tors = torch.tensor(
        z.coords_radians_no_H[:, 2][z.torsion_refinable_indices_no_H],
        dtype=torch.float32,
    )
    torsions = base_tors.unsqueeze(0).repeat(2, 1)
    torsions[1, 0] += 0.5
    out = zm_to_cart.zm_to_cart(
        torsions, d2,
        torch.tensor(z.bond_connection_no_H, dtype=torch.long),
        torch.tensor(z.angle_connection_no_H, dtype=torch.long),
        torch.tensor(z.torsion_connection_no_H, dtype=torch.long),
        refinable,
    )
    root = int(z.torsion_refinable_indices_no_H[0])
    affected = _descendants(z, root)
    assert root in affected and len(affected) < len(z.elements_no_H)
    for atom in range(len(z.elements_no_H)):
        if atom in affected:
            assert not torch.allclose(out[0, atom], out[1, atom], atol=1e-6)
        else:
            assert torch.allclose(out[0, atom], out[1, atom], atol=1e-6)


def test_rotation_matrices_are_proper_orthogonal_and_match_scipy_transposed() -> None:
    """Quaternion conversion yields proper orthogonal matrices and agrees with SciPy's transpose convention."""
    generator = torch.Generator().manual_seed(11)
    q = torch.rand((8, 4), generator=generator, dtype=torch.float32)
    q = q / q.norm(dim=1, keepdim=True)
    rotations = zm_to_cart.get_rotation_matrices(q)
    eye = torch.eye(3).expand(8, 3, 3)
    assert torch.allclose(rotations.transpose(1, 2) @ rotations, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rotations), torch.ones(8), atol=1e-5)
    assert torch.allclose(
        zm_to_cart.get_rotation_matrices(torch.tensor([[1.0, 0.0, 0.0, 0.0]])),
        torch.eye(3).unsqueeze(0),
        atol=1e-6,
    )
    for batch_index in range(8):
        values = q[batch_index].numpy()
        scipy_matrix = Rotation.from_quat([values[1], values[2], values[3], values[0]]).as_matrix()
        assert np.allclose(rotations[batch_index].numpy(), scipy_matrix.T, atol=1e-5)


def test_rotate_and_translate_applies_rotation_then_lattice_and_translation() -> None:
    """The rigid transform multiplies Cartesian coordinates by R, then inverse lattice, then translation."""
    cart = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]], dtype=torch.float32)
    angle = 0.35
    quaternion = torch.tensor(
        [[np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)]], dtype=torch.float32
    )
    rotation = zm_to_cart.get_rotation_matrices(quaternion)
    lattice_inv = torch.diag(torch.tensor([0.5, 0.25, 1.0]))
    translation = torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float32)
    out = zm_to_cart.rotate_and_translate(cart, rotation, translation, lattice_inv)
    expected = cart @ rotation @ lattice_inv + translation.unsqueeze(1)
    assert out.shape == (1, 2, 3)
    assert torch.allclose(out, expected, atol=1e-6)
    identity = torch.eye(3).unsqueeze(0)
    zero = torch.zeros((1, 3), dtype=torch.float32)
    assert torch.allclose(
        zm_to_cart.rotate_and_translate(cart, identity, zero, torch.eye(3)),
        cart,
        atol=1e-6,
    )
