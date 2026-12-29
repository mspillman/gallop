"""Z-matrix fragment index blocks and reference tensor construction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from gallop.core.chisqd_inputs.models import ZmTensors
from gallop.core.device import resolve_device

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


def _block_max(blocks: list[np.ndarray]) -> int:
    """Return the largest index across non-empty index blocks, or -1 if none."""
    non_empty = [block for block in blocks if block.size > 0]
    if not non_empty:
        return -1
    return int(np.hstack(non_empty).max())


def get_zm_related_tensors(
    crystal: Crystal, n_samples: int, dtype: torch.dtype, device: torch.device | str
) -> ZmTensors:
    """Build fragment index blocks and NeRF reference tensors for a crystal.

    The external and internal DoF tensors may contain information pertaining to
    multiple fragments. The information is indexed so that positions,
    rotations and torsions are assigned consistently across fragments::
        position_indices = [[0, 1, 2], [3, 4, 5]]
        rotation_indices = [[6, 7, 8, 9], [10, 11, 12, 13]]
        torsion_indices = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]

    Args:
        crystal: GALLOP structure object carrying ``zmatrices``.
        n_samples: Number of simultaneous samples to load.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification resolved through
            :func:`gallop.core.device.resolve_device`.

    Returns:
        A :class:`ZmTensors` input container of index blocks, connectivity tensors and
        reference coordinates.
    """
    device = resolve_device(device)
    position_indices: list[np.ndarray] = []
    rotation_indices: list[np.ndarray] = []
    torsion_indices: list[np.ndarray] = []
    zm_degrees_of_freedom: list[int] = []
    init_D2: list[Tensor] = []
    torsion_refinable_indices: list[Tensor] = []
    bond_connection: list[Tensor] = []
    angle_connection: list[Tensor] = []
    torsion_connection: list[Tensor] = []
    init_cart_coords: list[Tensor | None] = []

    for i, zm in enumerate(crystal.zmatrices):
        if i == 0:
            position_indices.append(np.arange(zm.position_degrees_of_freedom))
            rotation_indices.append(np.arange(zm.rotation_degrees_of_freedom))
            torsion_indices.append(np.arange(zm.internal_degrees_of_freedom))
        else:
            max_pos = _block_max(position_indices)
            max_rot = _block_max(rotation_indices)
            max_tor = _block_max(torsion_indices)
            position_indices.append(
                np.arange(zm.position_degrees_of_freedom) + max_pos + 1
            )
            rotation_indices.append(
                np.arange(zm.rotation_degrees_of_freedom) + max_rot + 1
            )
            torsion_indices.append(
                np.arange(zm.internal_degrees_of_freedom) + max_tor + 1
            )
        zm_degrees_of_freedom.append(int(zm.degrees_of_freedom))

        if crystal.ignore_H_atoms:
            init_D2_stacked = zm.initial_D2_no_H.reshape(
                1, zm.initial_D2_no_H.shape[0], zm.initial_D2_no_H.shape[1]
            ).repeat(n_samples, axis=0)
            torsion_refinable_indices.append(
                torch.from_numpy(zm.torsion_refinable_indices_no_H)
                .type(torch.long)
                .to(device)
            )
            if zm.degrees_of_freedom == 7:
                init_cart_coords.append(
                    torch.from_numpy(
                        zm.initial_cartesian_no_H.reshape(
                            1,
                            zm.initial_cartesian_no_H.shape[0],
                            zm.initial_cartesian_no_H.shape[1],
                        ).repeat(n_samples, axis=0)
                    )
                    .type(dtype)
                    .to(device)
                )
            else:
                init_cart_coords.append(None)
        else:
            init_D2_stacked = zm.initial_D2.reshape(
                1, zm.initial_D2.shape[0], zm.initial_D2.shape[1]
            ).repeat(n_samples, axis=0)
            torsion_refinable_indices.append(
                torch.from_numpy(zm.torsion_refinable_indices)
                .type(torch.long)
                .to(device)
            )
            if zm.degrees_of_freedom == 7:
                init_cart_coords.append(
                    torch.from_numpy(
                        zm.initial_cartesian.reshape(
                            1,
                            zm.initial_cartesian.shape[0],
                            zm.initial_cartesian.shape[1],
                        ).repeat(n_samples, axis=0)
                    )
                    .type(dtype)
                    .to(device)
                )
            else:
                init_cart_coords.append(None)

        init_D2.append(torch.from_numpy(init_D2_stacked).type(dtype).to(device))

        if crystal.ignore_H_atoms:
            bond_connection.append(
                torch.from_numpy(zm.bond_connection_no_H).type(torch.long).to(device)
            )
            angle_connection.append(
                torch.from_numpy(zm.angle_connection_no_H).type(torch.long).to(device)
            )
            torsion_connection.append(
                torch.from_numpy(zm.torsion_connection_no_H).type(torch.long).to(device)
            )
        else:
            bond_connection.append(
                torch.from_numpy(zm.bond_connection).type(torch.long).to(device)
            )
            angle_connection.append(
                torch.from_numpy(zm.angle_connection).type(torch.long).to(device)
            )
            torsion_connection.append(
                torch.from_numpy(zm.torsion_connection).type(torch.long).to(device)
            )

    # The external input layout is pos_zm_1..pos_zm_n, rot_zm_1..rot_zm_n.
    max_position = _block_max(position_indices)
    for r in rotation_indices:
        r += max_position + 1

    zm_position_indices = [
        torch.from_numpy(p).type(torch.long).to(device) for p in position_indices
    ]
    zm_rotation_indices = [
        torch.from_numpy(r).type(torch.long).to(device) for r in rotation_indices
    ]
    zm_torsion_indices = [
        torch.from_numpy(t).type(torch.long).to(device) for t in torsion_indices
    ]

    return ZmTensors(
        position=tuple(zm_position_indices),
        rotation=tuple(zm_rotation_indices),
        torsion=tuple(zm_torsion_indices),
        initial_D2=tuple(init_D2),
        zmatrices_degrees_of_freedom=tuple(zm_degrees_of_freedom),
        bond_connection=tuple(bond_connection),
        angle_connection=tuple(angle_connection),
        torsion_connection=tuple(torsion_connection),
        torsion_refinable_indices=tuple(torsion_refinable_indices),
        init_cart_coords=tuple(init_cart_coords),
    )


def get_dw_factors(crystal: Crystal) -> dict[str, float]:
    """Return merged Debye-Waller factors for all atoms in the Z-matrices.

    Later fragments overwrite earlier entries on element-key collisions.

    Args:
        crystal: GALLOP structure object carrying ``zmatrices``.

    Returns:
        Mapping of atom label to Debye-Waller factor.
    """
    dw_factors: dict[str, float] = {}
    for zm in crystal.zmatrices:
        dw_factors.update(zm.dw_factors)
    return dw_factors
