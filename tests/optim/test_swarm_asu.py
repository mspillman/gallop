"""Unit tests for the swarm ASU placement/geometry collaborator."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from pymatgen.core import Lattice

from gallop.core.crystal import Crystal
from gallop.core.space_group import resolve_space_group
from gallop.optim.settings import Settings
from gallop.optim.swarm.asu import (
    AsuPlacement,
    FragmentSpec,
    dihedral,
    mirror_representable,
    quaternions_from_rotation_matrices,
    rotation_matrices,
)
from gallop.optim.swarm.representation import SwarmConfig, SwarmRepresentation


def _placement(wrap: bool) -> tuple[AsuPlacement, FragmentSpec]:
    """Build an ASU placement helper and one-fragment column spec."""
    crystal = SimpleNamespace(
        total_position_degrees_of_freedom=3,
        total_rotation_degrees_of_freedom=4,
        total_internal_degrees_of_freedom=0,
    )
    config = SwarmConfig.from_settings(
        Settings(
            pso_representation="angles" if wrap else "sincos",
            pso_quat_correct=True,
        )
    )
    representation = SwarmRepresentation(crystal, config)
    asu = AsuPlacement(crystal, representation, config)
    frag = FragmentSpec(
        pos=np.arange(3),
        rot=np.arange(3, 7),
        s0=None,
        s1=None,
        s2=None,
        n_atoms=0,
        ops=[0],
    )
    return asu, frag


def test_placement_roundtrip_angle_layout() -> None:
    """Angle-layout placements decode and write back fractional turns."""
    asu, frag = _placement(wrap=True)
    vec = np.array([[0.25, 0.3, 0.5, 1.0, 0.0, 0.0, 0.0]])
    t, q = asu.placement_from_vec(vec, frag, wrap=True)
    assert np.allclose(t, [[0.25, 0.3, 0.5]])
    assert q is not None
    out = np.zeros_like(vec)
    asu.write_placement(out, frag, t, q, wrap=True)
    assert np.allclose(out, vec)


def test_placement_roundtrip_sincos_layout() -> None:
    """Sin/cos-layout placements use stacked sines then cosines for translations."""
    asu, frag = _placement(wrap=False)
    turns = np.array([[0.25, 0.5, 0.75]])
    angles = 2 * np.pi * turns
    vec = np.zeros((1, 10))
    vec[:, :3] = np.sin(angles)
    vec[:, 3:6] = np.cos(angles)
    vec[:, 6:10] = np.array([[1.0, 0.0, 0.0, 0.0]])
    t, q = asu.placement_from_vec(vec, frag, wrap=False)
    assert np.allclose(t, turns)
    assert q is not None
    out = np.zeros_like(vec)
    asu.write_placement(out, frag, t, q, wrap=False)
    assert np.allclose(out, vec)


def test_rotation_matrix_and_quaternion_roundtrip() -> None:
    """Rotation matrices invert back to the same quaternion double-cover class."""
    rng = np.random.default_rng(21)
    quats = rng.normal(size=(8, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rotations = rotation_matrices(quats)
    recovered = quaternions_from_rotation_matrices(rotations)
    assert recovered.shape == quats.shape
    assert np.allclose(np.linalg.norm(recovered, axis=1), 1.0, atol=1e-12)
    dots = np.abs(np.einsum("nj,nj->n", recovered, quats))
    assert np.allclose(dots, 1.0, atol=1e-10)


def test_mirror_representable_rules() -> None:
    """Point/planar fragments are mirror-representable; a chiral tetrahedron is not."""
    planes = np.zeros(3, dtype=int)
    planar = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert mirror_representable(planar, planes, planes, planes, set())
    assert mirror_representable(planar[:2], planes, planes, planes, set())
    tetrahedron = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
    )
    bonds = np.full(4, -1, dtype=int)
    assert not mirror_representable(tetrahedron, bonds, bonds, bonds, set())


def test_dihedral_matches_known_right_angle() -> None:
    """The dihedral helper returns the expected signed torsion for a simple frame."""
    p0 = np.array([1.0, 0.0, 0.0])
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.0, 1.0, 0.0])
    p3 = np.array([0.0, 1.0, 1.0])
    assert np.isclose(abs(dihedral(p0, p1, p2, p3)), np.pi / 2)


def _nonstandard_setting_crystal() -> Crystal:
    """Build a Crystal carrying the non-standard SG 14 b3 affine setting."""
    resolved = resolve_space_group(it_number=14, setting="3")
    crystal = Crystal(name="asu_nonstandard", ignore_H_atoms=True)
    crystal.lattice = Lattice.from_parameters(10.0, 11.0, 12.0, 90.0, 105.0, 90.0)
    crystal.space_group = resolved
    crystal.sg_number = 14
    crystal.affine_matrices = crystal.get_affine_matrices()
    crystal.total_position_degrees_of_freedom = 3
    crystal.total_rotation_degrees_of_freedom = 0
    crystal.total_internal_degrees_of_freedom = 0
    crystal.zmatrices = [
        SimpleNamespace(
            degrees_of_freedom=3,
            initial_cartesian_no_H=np.zeros((1, 3)),
        )
    ]
    crystal.centrosymmetric = crystal.check_centre_of_symmetry()
    return crystal


def test_asu_placement_uses_nonstandard_setting_affines_and_minimal_image() -> None:
    """ASU placement derives images from the resolved non-standard setting operations."""
    crystal = _nonstandard_setting_crystal()
    config = SwarmConfig.from_settings(
        Settings(pso_representation="angles", pso_quat_correct=True)
    )
    representation = SwarmRepresentation(crystal, config)
    asu = AsuPlacement(crystal, representation, config)
    setup = asu.setup()
    expected_affines = crystal.affine_matrices
    assert len(setup["ops"]) == expected_affines.shape[0]
    for (rotation, translation), affine in zip(
        setup["ops"], expected_affines, strict=True
    ):
        assert np.allclose(rotation, affine[:3, :3])
        assert np.allclose(translation, affine[:3, 3])
    frag = setup["frags"][0]
    ref_vec = np.array([[0.1, 0.2, 0.3]])
    candidate_t, candidate_q = asu.fragment_images(ref_vec, None, frag, setup)
    assert candidate_q is None and candidate_t is not None
    assert candidate_t.shape == (len(frag["ops"]), 1, 3)
    for candidate_index, op_index in enumerate(frag["ops"]):
        rotation, translation = setup["ops"][op_index]
        expected = (ref_vec[0] @ rotation.T + translation) % 1.0
        assert np.allclose(candidate_t[candidate_index, 0], expected)
    particle = candidate_t[-1].reshape(1, 3)
    assert np.allclose(particle[0], [0.6, 0.3, 0.3])
    minimal = asu.minimal_image(ref_vec, particle, setup)
    assert np.allclose(minimal % 1.0, particle % 1.0, atol=1e-12)
