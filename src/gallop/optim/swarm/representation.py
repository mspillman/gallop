"""Typed DoF representation, layout and quaternion helpers for the swarm.

The swarm state is stored in one of two layouts:

``angles``
    One column per degree of freedom: translations in fractional turns
    (stored in ``[0, 1)``), quaternion components (unit-normalised), torsions
    in radians (stored in ``[-pi, pi)``). The velocity update takes wrapped
    minimal-image differences on the periodic columns and clamps each column
    at ``clamp_frac`` of its native periodic span (or the quaternion span).
``sincos``
    Alternative representation: translations and torsions as stacked
    ``(sin, cos)`` pairs, quaternions as normalised components. Velocity
    differences are plain and clamping is a flat ``[-vmax, vmax]`` clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from gallop.optim.settings import Settings

RepresentationKind = Literal["angles", "sincos"]


@dataclass(frozen=True, slots=True)
class DofCounts:
    """Resolved per-structure degree-of-freedom counts."""

    n_pos: int
    n_rot: int
    n_tors: int

    @property
    def n_quaternions(self) -> int:
        """Number of four-component quaternion blocks."""
        return self.n_rot // 4

    @property
    def external_width(self) -> int:
        """Width of the external degrees of freedom."""
        return self.n_pos + self.n_rot


@dataclass(frozen=True, slots=True)
class VelocityLayout:
    """Column metadata needed by the velocity update and clamping rules."""

    col_period: np.ndarray | None
    quat_slices: list[tuple[int, int]] | None


@dataclass(frozen=True, slots=True)
class SwarmConfig:
    """Typed dispatch configuration resolved from frozen optimiser settings."""

    representation: RepresentationKind
    quat_correct: bool
    haar_init: bool
    asu: bool
    perm: bool
    clamp_frac: float

    @classmethod
    def from_settings(cls, settings: Settings) -> SwarmConfig:
        """Validate and convert settings into the collaborator configuration."""
        kind = settings.pso_representation
        if kind not in ("angles", "sincos"):
            raise ValueError(
                f"pso_representation must be 'angles' or 'sincos', got {kind!r}"
            )
        return cls(
            representation=cast(RepresentationKind, kind),
            quat_correct=bool(settings.pso_quat_correct),
            haar_init=bool(settings.pso_haar_init),
            asu=bool(settings.pso_asu),
            perm=bool(settings.pso_perm),
            clamp_frac=float(settings.pso_clamp_frac),
        )


def wrap_fractional(t: np.ndarray) -> np.ndarray:
    """Wrap fractional translations into ``[0, 1)``."""
    return cast(np.ndarray, t - np.floor(t))


def wrapped_norm(t: np.ndarray) -> np.ndarray:
    """Component-wise wrapped L2 norm of fractional translations (..., 3)."""
    return cast(np.ndarray, np.linalg.norm(t - np.round(t), axis=-1))


class SwarmRepresentation:
    """Convert between GALLOP DoF and the swarm position vector.

    The collaborator owns the typed representation dispatch: layout widths,
    angle/sin-cos conversion, wrapped reference differences, quaternion
    canonicalisation/tangent projection and velocity clamping.
    """

    def __init__(self, crystal: Any, config: SwarmConfig) -> None:
        """Bind a structure and the resolved swarm configuration."""
        self._crystal = crystal
        self.config = config

    @property
    def is_angles(self) -> bool:
        """Whether the angle-space representation is active."""
        return self.config.representation == "angles"

    def counts(self) -> DofCounts:
        """Return the structure's DoF counts, computing them if necessary."""
        crystal = self._crystal
        if (
            crystal.total_position_degrees_of_freedom is None
            or crystal.total_rotation_degrees_of_freedom is None
            or crystal.total_internal_degrees_of_freedom is None
        ):
            crystal.get_total_degrees_of_freedom()
        return DofCounts(
            n_pos=int(crystal.total_position_degrees_of_freedom),
            n_rot=int(crystal.total_rotation_degrees_of_freedom),
            n_tors=int(crystal.total_internal_degrees_of_freedom),
        )

    def position_from_dof(
        self, external: np.ndarray, internal: np.ndarray
    ) -> np.ndarray:
        """Encode GALLOP external/internal DoF as a swarm position vector."""
        counts = self.counts()
        if self.is_angles:
            return _position_from_dof_angles(counts, external, internal)
        return _position_from_dof_sincos(counts, external, internal)

    def dof_from_position(self, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode a swarm position vector back to GALLOP DoF."""
        counts = self.counts()
        if self.is_angles:
            return _dof_from_position_angles(counts, position)
        return _dof_from_position_sincos(counts, position)

    def velocity_layout(self) -> VelocityLayout:
        """Return column metadata for wrapped differences and quaternion blocks."""
        angles = self.is_angles
        if not angles and not self.config.quat_correct:
            return VelocityLayout(col_period=None, quat_slices=None)
        counts = self.counts()
        n_pos, n_rot, n_tors = counts.n_pos, counts.n_rot, counts.n_tors
        col_period: np.ndarray | None = None
        if angles:
            width = n_pos + n_rot + n_tors
            offset = n_pos
            col_period = np.zeros(width)
            col_period[:n_pos] = 1.0
            col_period[offset + n_rot :] = 2.0 * np.pi
        else:
            offset = 2 * n_pos
        quat_slices: list[tuple[int, int]] | None = None
        if self.config.quat_correct:
            quat_slices = [
                (offset + 4 * i, offset + 4 * (i + 1))
                for i in range(counts.n_quaternions)
            ]
        return VelocityLayout(col_period=col_period, quat_slices=quat_slices)

    def reference_difference(
        self,
        reference: np.ndarray,
        position: np.ndarray,
        col_period: np.ndarray | None,
        quat_slices: list[tuple[int, int]] | None,
    ) -> np.ndarray:
        """Minimal-image, sign-canonicalised pull difference ``reference - position``.

        Periodic columns use wrapped differences. Quaternion columns use the
        reference sign closest to the particle's quaternion before differencing.
        """
        diff = reference - position
        if col_period is not None:
            cols = col_period > 0
            if cols.any():
                period = col_period[cols].reshape(1, -1)
                d = diff[:, cols]
                diff[:, cols] = d - period * np.round(d / period)
        if quat_slices is not None:
            reference_is_2d = reference.ndim == 2
            for start, end in quat_slices:
                q = position[:, start:end]
                ref_slice = (
                    reference[:, start:end] if reference_is_2d else reference[start:end]
                )
                dot = (ref_slice * q).sum(axis=1, keepdims=True)
                sign = np.where(dot < 0, -1.0, 1.0)
                diff[:, start:end] = sign * ref_slice - position[:, start:end]
        return cast(np.ndarray, diff)

    def project_quaternion_velocity(
        self,
        velocity: np.ndarray,
        position: np.ndarray,
        quat_slices: list[tuple[int, int]] | None,
    ) -> np.ndarray:
        """Project quaternion velocity blocks onto the tangent space at position."""
        if quat_slices is not None:
            for start, end in quat_slices:
                q = position[:, start:end]
                q = q / np.sqrt((q**2).sum(axis=1, keepdims=True))
                v = velocity[:, start:end]
                velocity[:, start:end] = v - (v * q).sum(axis=1, keepdims=True) * q
        return velocity

    def clamp_velocity(
        self,
        velocity: np.ndarray,
        col_period: np.ndarray | None,
        vmax: float,
    ) -> None:
        """Clamp velocities in place according to the active representation."""
        if self.is_angles:
            if col_period is None:
                raise ValueError(
                    "angle-space velocity clamping requires column periods"
                )
            limit = np.where(
                col_period > 0,
                vmax * col_period * self.config.clamp_frac,
                2.0 * self.config.clamp_frac * vmax,
            )
            np.clip(velocity, -limit, limit, out=velocity)
            return
        unlimited = velocity
        velocity[unlimited > vmax] = vmax
        velocity[unlimited < -1 * vmax] = -1 * vmax


def _normalise_quaternions(rotation: np.ndarray, n_quaternions: int) -> np.ndarray:
    """Normalise ``n_quaternions`` stacked 4-vectors, handling zero-rotation structures."""
    if n_quaternions == 0 or rotation.shape[1] == 0:
        return rotation
    rotation_list = []
    for i in range(n_quaternions):
        quaternion = rotation[:, (i * 4) : (i + 1) * 4]
        quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
        rotation_list.append(quaternion)
    return np.hstack(rotation_list)


def _position_from_dof_angles(
    counts: DofCounts, external: np.ndarray, internal: np.ndarray
) -> np.ndarray:
    """Angle-space position: one column per DoF."""
    n_pos, n_rot = counts.n_pos, counts.n_rot
    blocks = [np.mod(np.copy(external[:, :n_pos]), 1.0)]
    rotation = np.copy(external[:, n_pos : n_pos + n_rot])
    for i in range(counts.n_quaternions):
        quaternion = rotation[:, (i * 4) : (i + 1) * 4]
        quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
        blocks.append(quaternion)
    torsions = np.mod(np.copy(internal) + np.pi, 2 * np.pi) - np.pi
    blocks.append(torsions)
    return np.hstack(blocks)


def _dof_from_position_angles(
    counts: DofCounts, position: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of the angle-space position encoder."""
    n_pos = counts.n_pos
    end_tors = position.shape[1] - counts.n_tors
    blocks = [np.mod(position[:, :n_pos], 1.0)]
    rotation = np.copy(position[:, n_pos:end_tors])
    for i in range(counts.n_quaternions):
        quaternion = rotation[:, (i * 4) : (i + 1) * 4]
        quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
        blocks.append(quaternion)
    external = np.hstack(blocks)
    internal = np.mod(position[:, end_tors:] + np.pi, 2 * np.pi) - np.pi
    return external, internal


def _position_from_dof_sincos(
    counts: DofCounts, external: np.ndarray, internal: np.ndarray
) -> np.ndarray:
    """Sin/cos position: translations and torsions embedded on the unit circle."""
    end_of_translations = counts.n_pos
    translation = np.copy(external[:, :end_of_translations])
    translation = translation % 1
    translation *= 2 * np.pi
    translation = np.hstack([np.sin(translation), np.cos(translation)])
    rotation = np.copy(external[:, end_of_translations:])
    rotation = _normalise_quaternions(rotation, counts.n_quaternions)
    return np.hstack([translation, rotation, np.sin(internal), np.cos(internal)])


def _dof_from_position_sincos(
    counts: DofCounts, position: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of the sin/cos position encoder."""
    total_position = counts.n_pos
    total_rotation = counts.n_rot
    total_torsional = counts.n_tors
    end_external = (2 * total_position) + total_rotation
    external = np.copy(position[:, :end_external])
    internal = np.copy(position[:, end_external:])
    pos_sines = external[:, :total_position]
    pos_cosines = external[:, total_position : 2 * total_position]
    translations = np.arctan2(pos_sines, pos_cosines) / (2 * np.pi)
    rotations = external[:, 2 * total_position :]
    rotations = _normalise_quaternions(rotations, counts.n_quaternions)
    external = np.hstack([translations, rotations])
    internal = np.arctan2(internal[:, :total_torsional], internal[:, total_torsional:])
    return external, internal
