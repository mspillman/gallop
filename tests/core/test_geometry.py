"""Geometry-kernel tests for D2 modification, NeRF conversion, rotations and rigid transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from gallop.core import chisqd_inputs, geometry
from gallop.core.crystal import Crystal
from gallop.core.fragments import Fragment
from gallop.io.zmatrix import add_zmatrix, read_fragment


def test_modify_d2_scales_refinable_torsion_columns() -> None:
    """Only refinable atoms have their cosine/sine D2 columns scaled by cos and sin of torsion."""
    d2 = torch.tensor(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]] * 2,
        dtype=torch.float32,
    )
    torsions = torch.tensor([[0.4, -0.7], [0.4, -0.7]], dtype=torch.float32)
    indices = torch.tensor([0, 2], dtype=torch.long)
    modified = geometry.modify_D2(torsions, d2, indices)
    assert modified.shape == d2.shape
    cos_phi, sin_phi = torch.cos(torsions), torch.sin(torsions)
    assert torch.allclose(modified[:, 0, 1], d2[:, 0, 1] * cos_phi[:, 0])
    assert torch.allclose(modified[:, 0, 2], d2[:, 0, 2] * sin_phi[:, 0])
    assert torch.allclose(modified[:, 2, 1], d2[:, 2, 1] * cos_phi[:, 1])
    assert torch.allclose(modified[:, 2, 2], d2[:, 2, 2] * sin_phi[:, 1])
    assert torch.equal(modified[:, 1, :], d2[:, 1, :])


def test_torch_zm_to_cart_matches_numpy_reference(data_dir: Path) -> None:
    """The batched Torch NeRF conversion reproduces the NumPy Z-matrix Cartesian coordinates."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    refinable = torch.tensor(z.torsion_refinable_indices_no_H, dtype=torch.long)
    initial_d2 = torch.tensor(z.initial_D2_no_H, dtype=torch.float32)
    d2_batch = initial_d2.unsqueeze(0).repeat(2, 1, 1)
    torsions = (
        torch.tensor(
            z.coords_radians_no_H[:, 2][z.torsion_refinable_indices_no_H],
            dtype=torch.float32,
        )
        .reshape(1, -1)
        .repeat(2, 1)
    )
    out = geometry.zm_to_cart(
        torsions,
        d2_batch,
        torch.tensor(z.bond_connection_no_H, dtype=torch.long),
        torch.tensor(z.angle_connection_no_H, dtype=torch.long),
        torch.tensor(z.torsion_connection_no_H, dtype=torch.long),
        refinable,
    )
    assert out.shape == (2, 20, 3)
    assert torch.allclose(out[0], out[1])
    assert np.abs(out[0].numpy() - z.initial_cartesian_no_H).max() < 1e-5


def _descendants(z: Fragment, root: int) -> set[int]:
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
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    refinable = torch.tensor(z.torsion_refinable_indices_no_H, dtype=torch.long)
    d2 = (
        torch.tensor(z.initial_D2_no_H, dtype=torch.float32)
        .unsqueeze(0)
        .repeat(2, 1, 1)
    )
    base_tors = torch.tensor(
        z.coords_radians_no_H[:, 2][z.torsion_refinable_indices_no_H],
        dtype=torch.float32,
    )
    torsions = base_tors.unsqueeze(0).repeat(2, 1)
    torsions[1, 0] += 0.5
    out = geometry.zm_to_cart(
        torsions,
        d2,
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


def test_torch_zm_to_cart_clamps_degenerate_normals(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Degenerate zero-length/collinear frames log warnings and produce finite coordinates."""
    init_d2 = torch.ones((1, 4, 3), dtype=torch.float32)
    links = torch.zeros(4, dtype=torch.long)
    with caplog.at_level("WARNING", logger="gallop.core.geometry"):
        out = geometry.zm_to_cart(
            torch.zeros((1, 0), dtype=torch.float32),
            init_d2,
            links,
            links,
            links,
            torch.empty(0, dtype=torch.long),
        )
    assert torch.isfinite(out).all()
    assert "Degenerate NeRF geometry" in caplog.text


def test_rotation_matrices_are_proper_orthogonal_and_match_scipy_transposed() -> None:
    """Quaternion conversion yields proper orthogonal matrices and agrees with SciPy's transpose convention."""
    generator = torch.Generator().manual_seed(11)
    q = torch.rand((8, 4), generator=generator, dtype=torch.float32)
    q = q / q.norm(dim=1, keepdim=True)
    rotations = geometry.get_rotation_matrices(q)
    eye = torch.eye(3).expand(8, 3, 3)
    assert torch.allclose(rotations.transpose(1, 2) @ rotations, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rotations), torch.ones(8), atol=1e-5)
    assert torch.allclose(
        geometry.get_rotation_matrices(torch.tensor([[1.0, 0.0, 0.0, 0.0]])),
        torch.eye(3).unsqueeze(0),
        atol=1e-6,
    )
    for batch_index in range(8):
        values = q[batch_index].numpy()
        scipy_matrix = Rotation.from_quat(
            [values[1], values[2], values[3], values[0]]
        ).as_matrix()
        assert np.allclose(
            rotations[batch_index].detach().numpy(), scipy_matrix.T, atol=1e-5
        )


def test_rotate_and_translate_applies_rotation_then_lattice_and_translation() -> None:
    """The rigid transform multiplies Cartesian coordinates by R, then inverse lattice, then translation."""
    cart = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]], dtype=torch.float32)
    angle = 0.35
    quaternion = torch.tensor(
        [[np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)]], dtype=torch.float32
    )
    rotation = geometry.get_rotation_matrices(quaternion)
    lattice_inv = torch.diag(torch.tensor([0.5, 0.25, 1.0]))
    translation = torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float32)
    out = geometry.rotate_and_translate(cart, rotation, translation, lattice_inv)
    expected = cart @ rotation @ lattice_inv + translation.unsqueeze(1)
    assert out.shape == (1, 2, 3)
    assert torch.allclose(out, expected, atol=1e-6)
    identity = torch.eye(3).unsqueeze(0)
    zero = torch.zeros((1, 3), dtype=torch.float32)
    assert torch.allclose(
        geometry.rotate_and_translate(cart, identity, zero, torch.eye(3)),
        cart,
        atol=1e-6,
    )


def _mixed_fragment_tensors(n_samples: int = 2) -> dict[str, object]:
    """Build single-atom, rigid-body and flexible-fragment inputs for mixed-coordinate tests."""
    external = torch.zeros((n_samples, 17), dtype=torch.float32)
    external[:, 0:3] = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])[:n_samples]
    external[:, 3:6] = torch.tensor([[0.0, 0.1, 0.0], [0.2, 0.0, 0.1]])[:n_samples]
    external[:, 6:10] = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n_samples)
    external[:, 10:13] = torch.tensor([[0.05, 0.0, 0.0], [0.1, 0.05, 0.0]])[:n_samples]
    external[:, 13:17] = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n_samples)
    internal = torch.tensor([[0.2], [0.4]][:n_samples], dtype=torch.float32)
    d2 = (
        torch.tensor(
            [[1.0, 0.5, 0.5], [1.0, 0.5, 0.5], [1.0, 0.5, 0.5]], dtype=torch.float32
        )
        .unsqueeze(0)
        .repeat(n_samples, 1, 1)
    )
    return dict(
        external=external,
        internal=internal,
        position=[[0, 1, 2], [3, 4, 5], [10, 11, 12]],
        rotation=[[], [6, 7, 8, 9], [13, 14, 15, 16]],
        torsion=[[], [], [0]],
        initial_D2=[torch.zeros((n_samples, 0, 3)), torch.zeros((n_samples, 0, 3)), d2],
        zmatrices_degrees_of_freedom=[3, 7, 8],
        bond_connection=[
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.tensor([-1, 0, 0], dtype=torch.long),
        ],
        angle_connection=[
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.tensor([-1, -1, 1], dtype=torch.long),
        ],
        torsion_connection=[
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.tensor([-1, -1, -1], dtype=torch.long),
        ],
        torsion_refinable_indices=[
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.tensor([2], dtype=torch.long),
        ],
        lattice_inv_matrix=torch.eye(3, dtype=torch.float32),
        init_cart_coords=[
            torch.zeros((n_samples, 0, 3)),
            torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                ],
                dtype=torch.float32,
            )[:n_samples],
            torch.zeros((n_samples, 0, 3)),
        ],
    )


def _inputs(tensors: dict[str, object]) -> chisqd_inputs.ChisqdInputs:
    """Wrap mixed-fragment geometry test tensors in a minimal typed input container."""
    external = tensors["external"]
    assert isinstance(external, torch.Tensor)
    return chisqd_inputs.ChisqdInputs(
        external=external,
        internal=tensors["internal"],  # type: ignore[arg-type]
        hkl=torch.zeros((3, 1)),
        prefix_full=torch.ones((1, 1)),
        affine=torch.eye(4).unsqueeze(0),
        lattice_inv=tensors["lattice_inv_matrix"],  # type: ignore[arg-type]
        observed=torch.zeros(1),
        inv_cov=torch.eye(1),
        chisqd_scale_sum_1_1=torch.zeros(1),
        centrosymmetric=True,
        position=tuple(
            torch.tensor(item, dtype=torch.long) for item in tensors["position"]
        ),  # type: ignore[arg-type]
        rotation=tuple(
            torch.tensor(item, dtype=torch.long) for item in tensors["rotation"]
        ),  # type: ignore[arg-type]
        torsion=tuple(
            torch.tensor(item, dtype=torch.long) for item in tensors["torsion"]
        ),  # type: ignore[arg-type]
        initial_D2=tuple(tensors["initial_D2"]),  # type: ignore[arg-type]
        zmatrices_degrees_of_freedom=tuple(tensors["zmatrices_degrees_of_freedom"]),  # type: ignore[arg-type]
        bond_connection=tuple(tensors["bond_connection"]),  # type: ignore[arg-type]
        angle_connection=tuple(tensors["angle_connection"]),  # type: ignore[arg-type]
        torsion_connection=tuple(tensors["torsion_connection"]),  # type: ignore[arg-type]
        torsion_refinable_indices=tuple(tensors["torsion_refinable_indices"]),  # type: ignore[arg-type]
        init_cart_coords=tuple(tensors["init_cart_coords"]),  # type: ignore[arg-type]
    )


def test_asymmetric_coords_mixed_fragment_types() -> None:
    """Mixed single-atom, rigid-body and flexible fragments preserve atom order and sizes."""
    tensors = _mixed_fragment_tensors(2)
    out = geometry.asymmetric_coords(_inputs(tensors), backend="reference")
    assert out.shape == (2, 6, 3)
    assert torch.allclose(out[:, 0, :], tensors["external"][:, 0:3], atol=1e-6)
    assert torch.allclose(
        out[:, 1:3, :],
        tensors["init_cart_coords"][1] + tensors["external"][:, 3:6].unsqueeze(1),
        atol=1e-6,
    )
    assert torch.isfinite(out[:, 3:, :]).all()


def test_reference_atom_major_coords_equal_permuted_sample_major_view() -> None:
    """Reference atom-major coordinates are the contiguous (1, 2, 0) permutation of sample-major output."""
    tensors = _mixed_fragment_tensors(2)
    inputs = _inputs(tensors)
    sample_major = geometry.asymmetric_coords(inputs, backend="reference")
    atom_major = geometry.asymmetric_coords(
        inputs, backend="reference", atom_major=True
    )
    expected = sample_major.permute(1, 2, 0).contiguous()
    assert atom_major.shape == (sample_major.shape[1], 3, sample_major.shape[0])
    assert atom_major.is_contiguous()
    assert torch.equal(atom_major, expected)


def test_asymmetric_coords_fragment_dof_edges() -> None:
    """Degree-of-freedom tags route to translation, rigid-body and flexible paths; invalid tags translate."""
    base = _mixed_fragment_tensors(2)
    for dof in (3, 5):
        tensors = dict(base)
        tensors["zmatrices_degrees_of_freedom"] = [dof, 3, 3]
        tensors["position"] = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        tensors["rotation"] = [[], [], []]
        tensors["torsion"] = [[], [], []]
        tensors["init_cart_coords"] = [torch.zeros((2, 0, 3))] * 3
        out = geometry.asymmetric_coords(_inputs(tensors), backend="reference")
        assert out.shape == (2, 3, 3)
        assert torch.allclose(out[:, 0], base["external"][:, 0:3], atol=1e-6)
    rigid = _mixed_fragment_tensors(2)
    out = geometry.asymmetric_coords(_inputs(rigid), backend="reference")
    translated_rigid = rigid["init_cart_coords"][1] + rigid["external"][
        :, 3:6
    ].unsqueeze(1)
    assert torch.allclose(out[:, 1:3], translated_rigid, atol=1e-6)
    flexible_changed = dict(rigid)
    flexible_changed["internal"] = rigid["internal"] + 0.5
    changed_out = geometry.asymmetric_coords(
        _inputs(flexible_changed), backend="reference"
    )
    assert not torch.allclose(out[:, 3:], changed_out[:, 3:], atol=1e-6)


def test_geometry_module_has_no_retired_codegen_writer_helpers() -> None:
    """Geometry exposes the eager helpers only and retains no dead source-generation writers."""
    assert not hasattr(geometry, "zm_to_cart_writer")
    assert not hasattr(geometry, "unrolled_module_writer")


def test_get_asymmetric_coords_from_numpy_matches_oracle_and_defaults_to_one_sample(
    data_dir: Path,
) -> None:
    """The NumPy wrapper matches the geometry oracle and defaults n_samples to one sample."""
    s = Crystal(name="Fam", ignore_H_atoms=True)
    s.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(s, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    s.get_total_degrees_of_freedom(verbose=False)
    external = np.zeros((2, 7), dtype=float)
    external[:, 3:7] = [1.0, 0.0, 0.0, 0.0]
    internal = np.zeros((2, 7), dtype=float)
    out = geometry.get_asymmetric_coords_from_numpy(
        s,
        external,
        internal,
        n_samples=2,
        device=torch.device("cpu"),
        verbose=False,
        backend="reference",
    )
    inputs = chisqd_inputs.build_chisqd_inputs(
        s,
        external=external,
        internal=internal,
        n_samples=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    expected = (
        geometry.asymmetric_coords(inputs, backend="reference").detach().cpu().numpy()
    )
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 20, 3)
    assert np.allclose(out, expected, atol=1e-6)
    default_single = geometry.get_asymmetric_coords_from_numpy(
        s,
        external[:1],
        internal[:1],
        device=torch.device("cpu"),
        verbose=False,
        backend="reference",
    )
    assert default_single.shape == (1, 20, 3)
    assert np.allclose(default_single, out[:1], atol=1e-6)
