"""Unit tests for the swarm representation collaborator."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gallop.optim.settings import Settings
from gallop.optim.swarm_representation import (
    DofCounts,
    SwarmConfig,
    SwarmRepresentation,
    wrap_fractional,
    wrapped_norm,
)


def _config(
    *,
    representation: str = "angles",
    quat: bool = True,
    clamp_frac: float = 0.1,
) -> SwarmConfig:
    """Build a typed swarm configuration for representation tests."""
    return SwarmConfig.from_settings(
        Settings(
            pso_representation=representation,
            pso_quat_correct=quat,
            pso_clamp_frac=clamp_frac,
        )
    )


def _crystal(pos: int = 1, rot: int = 4, tors: int = 1) -> SimpleNamespace:
    """Synthetic structure carrying only the resolved DoF totals."""
    return SimpleNamespace(
        total_position_degrees_of_freedom=pos,
        total_rotation_degrees_of_freedom=rot,
        total_internal_degrees_of_freedom=tors,
    )


def test_config_from_settings_validates_representation_and_fields() -> None:
    """Settings fields become typed dispatch fields; unknown layouts are rejected."""
    config = _config(representation="sincos", quat=False, clamp_frac=0.25)
    assert config.representation == "sincos"
    assert config.quat_correct is False
    assert config.haar_init is True
    assert config.asu is True
    assert config.perm is False
    assert config.clamp_frac == 0.25
    with pytest.raises(ValueError, match="pso_representation"):
        SwarmConfig.from_settings(Settings(pso_representation="unknown"))


def test_dof_counts_derived_widths() -> None:
    """Counts expose quaternion block count and external width."""
    counts = DofCounts(n_pos=3, n_rot=8, n_tors=2)
    assert counts.n_quaternions == 2
    assert counts.external_width == 11


def test_angle_position_roundtrip() -> None:
    """Angle-space positions encode one column per DoF and decode back."""
    rep = SwarmRepresentation(_crystal(), _config())
    external = np.array([[0.25, 1.0, 0.0, 0.0, 0.0]])
    internal = np.array([[0.5]])
    position = rep.position_from_dof(external, internal)
    assert position.shape == (1, 6)
    assert np.allclose(position, [[0.25, 1.0, 0.0, 0.0, 0.0, 0.5]])
    out_ext, out_int = rep.dof_from_position(position)
    assert np.allclose(out_ext, external)
    assert np.allclose(out_int, internal)


def test_sincos_position_roundtrip() -> None:
    """Sin/cos positions embed translations and torsions on the unit circle."""
    rep = SwarmRepresentation(_crystal(), _config(representation="sincos", quat=False))
    external = np.array([[0.25, 1.0, 0.0, 0.0, 0.0]])
    internal = np.array([[0.5]])
    position = rep.position_from_dof(external, internal)
    assert position.shape == (1, 8)
    assert np.allclose(np.linalg.norm(position[:, :2], axis=1), 1.0)
    assert np.allclose(np.linalg.norm(position[:, -2:], axis=1), 1.0)
    out_ext, out_int = rep.dof_from_position(position)
    assert np.allclose(np.mod(out_ext[:, :1], 1.0), np.mod(external[:, :1], 1.0))
    assert np.allclose(out_ext[:, 1:], external[:, 1:], atol=1e-12)
    assert np.allclose(out_int, internal, atol=1e-12)


def test_velocity_layouts_reflect_configuration() -> None:
    """Layout metadata matches the active representation and quaternion flag."""
    angles_quat = SwarmRepresentation(_crystal(), _config()).velocity_layout()
    assert angles_quat.col_period is not None
    assert angles_quat.col_period.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 2 * np.pi]
    assert angles_quat.quat_slices == [(1, 5)]

    angles_noquat = SwarmRepresentation(
        _crystal(), _config(quat=False)
    ).velocity_layout()
    assert angles_noquat.col_period is not None
    assert angles_noquat.quat_slices is None

    sincos_quat = SwarmRepresentation(
        _crystal(), _config(representation="sincos")
    ).velocity_layout()
    assert sincos_quat.col_period is None
    assert sincos_quat.quat_slices == [(2, 6)]

    sincos_none = SwarmRepresentation(
        _crystal(), _config(representation="sincos", quat=False)
    ).velocity_layout()
    assert sincos_none.col_period is None
    assert sincos_none.quat_slices is None


def test_reference_difference_wraps_periodic_and_canonicalises_quaternions() -> None:
    """Wrapped pulls take the short path and quaternion sign flips cancel."""
    rep = SwarmRepresentation(_crystal(), _config())
    position = np.array([[0.99, -1.0, 0.0, 0.0, 0.0, -np.pi + 0.05]])
    reference = np.array([[0.01, 1.0, 0.0, 0.0, 0.0, np.pi - 0.05]])
    diff = rep.reference_difference(
        reference,
        position,
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 2 * np.pi]),
        [(1, 5)],
    )
    assert np.allclose(diff, [[0.02, 0.0, 0.0, 0.0, 0.0, -0.1]], atol=1e-12)

    opposite_diff = rep.reference_difference(
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[-1.0, 0.0, 0.0, 0.0]]),
        None,
        [(0, 4)],
    )
    assert np.allclose(opposite_diff, 0.0)


def test_project_quaternion_velocity_removes_radial_component() -> None:
    """Quaternion velocity blocks are projected onto the tangent space."""
    rep = SwarmRepresentation(_crystal(), _config())
    position = np.array([[0.0, 1.0, 0.0, 0.0]])
    velocity = np.array([[1.5, 1.0, 2.0, 2.5]])
    projected = rep.project_quaternion_velocity(velocity, position, [(0, 4)])
    assert np.allclose(projected, [[1.5, 0.0, 2.0, 2.5]])
    assert np.allclose(np.sum(projected * position, axis=1), 0.0)


def test_clamp_velocity_per_period_and_flat_modes() -> None:
    """Angle mode clamps per periodic span; sin/cos mode uses the flat vmax clip."""
    angles = SwarmRepresentation(_crystal(), _config())
    velocity = np.array([[0.0, 1.0, 1.0, 1.0, 1.0, 4.0]])
    angles.clamp_velocity(velocity, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 2 * np.pi]), 1.0)
    assert np.allclose(velocity, [[0.0, 0.2, 0.2, 0.2, 0.2, 0.2 * np.pi]])

    sincos = SwarmRepresentation(
        _crystal(), _config(representation="sincos", quat=False)
    )
    flat = np.array([[10.0, -10.0, 0.5]])
    sincos.clamp_velocity(flat, None, 2.0)
    assert np.allclose(flat, [[2.0, -2.0, 0.5]])


def test_wrap_helpers_match_definitions() -> None:
    """Fractional wrapping and wrapped norms follow their closed forms."""
    assert np.allclose(wrap_fractional(np.array([-0.25, 1.25, 0.5])), [0.75, 0.25, 0.5])
    assert np.allclose(
        wrapped_norm(np.array([[1.1, 0.0, 0.0], [0.5, 0.5, 0.0]])),
        [0.1, np.sqrt(0.5)],
    )
