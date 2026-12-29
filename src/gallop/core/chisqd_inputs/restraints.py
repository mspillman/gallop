"""Frozen restraint input tensor construction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from gallop.core import restraints
from gallop.core.device import resolve_device

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


def _restraint_rows(
    restraints_list: list[list[float]],
    columns: int,
    field: str,
) -> np.ndarray:
    """Convert one restraint list to a rectangular float64 array, allowing emptiness."""
    if len(restraints_list) == 0:
        return np.empty((0, columns), dtype=np.float64)
    rows = np.asarray(restraints_list, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != columns:
        raise ValueError(f"{field} rows must have {columns} columns")
    return rows


def _restraint_index_tensor(array: np.ndarray, device: torch.device) -> Tensor:
    """Copy an integer restraint index array into a contiguous long tensor."""
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64)).to(
        device=device, dtype=torch.long
    )


def _restraint_value_tensor(
    array: np.ndarray, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Copy a floating-point restraint array into a contiguous tensor."""
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float64)).to(
        device=device, dtype=dtype
    )


def _restraint_atom_count(crystal: Crystal) -> int:
    """Return the atom count addressed by the crystal's restraint index tables."""
    if crystal.zmatrices:
        names_attr = "atom_names_no_H" if crystal.ignore_H_atoms else "atom_names"
        return sum(len(getattr(zmat, names_attr)) for zmat in crystal.zmatrices)
    if crystal.ignore_H_atoms and crystal.cif_frac_coords_no_H is not None:
        return int(crystal.cif_frac_coords_no_H.shape[0])
    if crystal.cif_frac_coords is not None:
        return int(crystal.cif_frac_coords.shape[0])
    return 0


def get_restraint_tensors(
    crystal: Crystal, dtype: torch.dtype, device: torch.device | str
) -> restraints.RestraintInputs:
    """Build the frozen restraint input container for one run.

    Topology and target values are read from the crystal once, filtered for
    hydrogen atoms when ``crystal.ignore_H_atoms`` is set, converted to the
    requested dtype/device, and stored with canonical active-type flags.

    Args:
        crystal: GALLOP structure carrying restraint lists and the lattice.
        dtype: Floating-point dtype for restraint values and weights.
        device: Target device specification.

    Returns:
        Frozen :class:`~gallop.core.restraints.RestraintInputs` input container with
        well-shaped empty blocks when a restraint family has no rows.
    """
    resolved_device = resolve_device(device)
    if crystal.ignore_H_atoms:
        distance_list = crystal.distance_restraints_no_H
        angle_list = crystal.angle_restraints_no_H
        torsion_list = crystal.torsion_restraints_no_H
    else:
        distance_list = crystal.distance_restraints
        angle_list = crystal.angle_restraints
        torsion_list = crystal.torsion_restraints
    distance_rows = _restraint_rows(distance_list, 4, "distance_restraints")
    angle_rows = _restraint_rows(angle_list, 6, "angle_restraints")
    torsion_rows = _restraint_rows(torsion_list, 6, "torsion_restraints")

    if crystal.lattice is None:
        raise ValueError("crystal must contain a lattice for restraint construction")
    lattice_matrix = torch.from_numpy(
        np.array(crystal.lattice.matrix, dtype=np.float64, copy=True)
    ).to(device=resolved_device, dtype=dtype)
    distance_atoms = _restraint_index_tensor(
        distance_rows[:, :2] if len(distance_rows) else np.empty((0, 2)),
        resolved_device,
    )
    distances = _restraint_value_tensor(
        distance_rows[:, 2] if len(distance_rows) else np.empty((0,)),
        dtype,
        resolved_device,
    )
    distance_weights = _restraint_value_tensor(
        distance_rows[:, 3] if len(distance_rows) else np.empty((0,)),
        dtype,
        resolved_device,
    )
    angle_atoms = _restraint_index_tensor(
        angle_rows[:, :4] if len(angle_rows) else np.empty((0, 4)),
        resolved_device,
    )
    if len(angle_rows):
        angle_radians = np.deg2rad(angle_rows[:, 4])
        cos_angles_values = np.cos(angle_radians)
        angle_weights_values = angle_rows[:, 5]
    else:
        cos_angles_values = np.empty((0,))
        angle_weights_values = np.empty((0,))
    cos_angles = _restraint_value_tensor(cos_angles_values, dtype, resolved_device)
    angle_weights = _restraint_value_tensor(
        angle_weights_values, dtype, resolved_device
    )
    torsion_atoms = _restraint_index_tensor(
        torsion_rows[:, :4] if len(torsion_rows) else np.empty((0, 4)),
        resolved_device,
    )
    if len(torsion_rows):
        torsion_radians = np.deg2rad(torsion_rows[:, 4])
        cos_torsions_values = np.cos(torsion_radians)
        sin_torsions_values = np.sin(torsion_radians)
        torsion_weights_values = torsion_rows[:, 5]
    else:
        cos_torsions_values = np.empty((0,))
        sin_torsions_values = np.empty((0,))
        torsion_weights_values = np.empty((0,))
    cos_torsions = _restraint_value_tensor(cos_torsions_values, dtype, resolved_device)
    sin_torsions = _restraint_value_tensor(sin_torsions_values, dtype, resolved_device)
    torsion_weights = _restraint_value_tensor(
        torsion_weights_values, dtype, resolved_device
    )
    active_types = frozenset(
        kind
        for kind, count in (
            (restraints.RestraintType.DISTANCE, len(distance_rows)),
            (restraints.RestraintType.ANGLE, len(angle_rows)),
            (restraints.RestraintType.TORSION, len(torsion_rows)),
        )
        if count > 0
    )
    inputs = restraints.RestraintInputs(
        lattice_matrix=lattice_matrix,
        active_types=active_types,
        distance_atoms=distance_atoms,
        distances=distances,
        distance_weights=distance_weights,
        angle_atoms=angle_atoms,
        cos_angles=cos_angles,
        angle_weights=angle_weights,
        torsion_atoms=torsion_atoms,
        sin_torsions=sin_torsions,
        cos_torsions=cos_torsions,
        torsion_weights=torsion_weights,
    )
    restraints.validate_atom_indices(inputs, _restraint_atom_count(crystal))
    return inputs
