"""Typed CIF result and trajectory writers for GALLOP runs."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
from pymatgen.core.structure import Structure

from gallop.core import geometry
from gallop.io.cif_writer import DASHCifWriter
from gallop.result import RunResult

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


@dataclass(frozen=True, slots=True)
class _BestResultState:
    """Best-particle rows, chi-squared value and preferred orientation for one result."""

    external: np.ndarray
    internal: np.ndarray
    best_chisqd: float
    preferred_orientation: dict[str, Any] | None


def _geometry_dtype(coordinates: np.ndarray) -> torch.dtype:
    """Match geometry working precision to stored result coordinates."""
    return (
        torch.float64 if np.asarray(coordinates).dtype == np.float64 else torch.float32
    )


def _select_best_result_state(result: RunResult) -> _BestResultState:
    """Select the best result rows once and build the matching preferred-orientation metadata."""
    chisqd_values = result.chisqd
    best_chisqd_value = np.min(chisqd_values)
    best_mask = chisqd_values == best_chisqd_value
    preferred_orientation: dict[str, Any] | None = None
    if result.po_axis is not None and result.md_factor is not None:
        preferred_orientation = {
            "axis": result.po_axis,
            "magnitude": result.md_factor[best_mask][0],
        }
    return _BestResultState(
        external=result.external[best_mask],
        internal=result.internal[best_mask],
        best_chisqd=float(best_chisqd_value),
        preferred_orientation=preferred_orientation,
    )


def _best_asymmetric_coordinates(
    crystal: Crystal,
    best_state: _BestResultState,
    frac_coords_override: np.ndarray | None,
) -> np.ndarray:
    """Return best-state fractional coordinates, using an override when supplied."""
    if frac_coords_override is not None:
        return frac_coords_override
    best_crystal = copy.copy(crystal)
    best_crystal.ignore_H_atoms = False
    return geometry.get_asymmetric_coords_from_numpy(
        best_crystal,
        best_state.external,
        best_state.internal,
        dtype=_geometry_dtype(best_state.external),
        verbose=False,
    )


def _clamp_reflection_count(crystal: Crystal, n_reflections: int | None) -> int:
    """Clamp an optional reflection count to the reflections available on the crystal."""
    if crystal.hkl is None:
        raise ValueError("crystal has no reflection data")
    available_reflections = len(crystal.hkl)
    if n_reflections is None or n_reflections > available_reflections:
        return available_reflections
    return n_reflections


def _collect_result_atoms(
    crystal: Crystal, *, filter_hydrogens: bool
) -> tuple[list[str], list[float], list[str]]:
    """Collect species, occupancies and atom names from the crystal Z-matrices."""
    species: list[str] = []
    occupancies: list[float] = []
    atom_names: list[str] = []
    for zmatrix in crystal.zmatrices:
        species += zmatrix.elements
        occupancies += zmatrix.occus.tolist()
        atom_names += zmatrix.atom_names
    if filter_hydrogens:
        keep = [index for index, symbol in enumerate(species) if symbol != "H"]
        species = [species[index] for index in keep]
        occupancies = [occupancies[index] for index in keep]
        atom_names = [atom_names[index] for index in keep]
    return species, occupancies, atom_names


def _build_output_structure(
    crystal: Crystal,
    *,
    species: list[str],
    occupancies: list[float],
    frac_coords: np.ndarray,
) -> Structure:
    """Build the pymatgen structure written for the best result state."""
    species_and_occupancies = [
        {symbol: occupancy} for symbol, occupancy in zip(species, occupancies)
    ]
    if crystal.lattice is None:
        raise ValueError("crystal has no lattice")
    return Structure(
        lattice=crystal.lattice,
        species=species_and_occupancies,
        coords=frac_coords[0][: len(species)],
    )


def _derive_z_prime(species: list[str], zmatrix_count: int) -> int:
    """Derive Z' from the reduced formula of the written species and Z-matrix count."""
    element_counts = np.unique(np.asarray(species), return_counts=True)[1]
    reduced_formula = int(np.gcd.reduce(element_counts))
    return min(reduced_formula, zmatrix_count)


def _unique_site_labels(atom_names: list[str]) -> list[str] | None:
    """Return atom labels only when every atom name is unique."""
    if len(set(atom_names)) == len(atom_names):
        return atom_names
    return None


def _build_result_comment(
    crystal: Crystal, result: RunResult, best_state: _BestResultState
) -> str:
    """Build the GALLOP coordinate and optional profile comment block for a result CIF."""
    external_comment = "# GALLOP External Coords = " + ",".join(
        list(best_state.external[0].astype(str))
    )
    internal_comment = "# GALLOP Internal Coords = " + ",".join(
        list(best_state.internal[0].astype(str))
    )
    comment = external_comment + "\n" + internal_comment
    if (
        crystal.source is not None
        and crystal.source.lower() == "dash"
        and result.profile_chisqd is not None
    ):
        comment += "\n# Profile chisqd = " + str(np.around(result.profile_chisqd, 3))
    return comment


def _resolve_result_cif_names(
    crystal: Crystal,
    result: RunResult,
    best_state: _BestResultState,
    *,
    n_reflections: int,
    filename_root: str | None,
    start_time: float | None,
    data_name: str | None,
) -> tuple[str, str]:
    """Resolve the result CIF output filename and data-block name."""
    resolved_root = crystal.name if filename_root is None else filename_root
    run_number = result.iteration + 1
    stem = (
        f"{resolved_root}_{run_number:04d}_{best_state.best_chisqd:.3f}_chisqd_"
        f"{n_reflections}_refs"
    )
    if start_time is not None:
        elapsed_minutes = (time.time() - start_time) / 60
        filename = f"{stem}_{elapsed_minutes:.1f}_mins.cif"
    else:
        filename = f"{stem}.cif"
    return filename, data_name or filename


def _prepare_result_cif_writer(
    crystal: Crystal,
    structure: Structure,
    *,
    comment: str,
    site_labels: list[str] | None,
    preferred_orientation: dict[str, Any] | None,
    z_prime: int,
    data_name: str,
) -> DASHCifWriter:
    """Create the result CIF writer with crystal metadata and derived document fields."""
    return DASHCifWriter(
        structure,
        space_group=crystal.space_group,
        comment=comment,
        site_labels=site_labels,
        preferred_orientation=preferred_orientation,
        wavelength=crystal.wavelength,
        Z_prime=z_prime,
        temperature=crystal.temperature,
        data_name=data_name,
    )


def _best_result_cif_document(
    crystal: Crystal,
    result: RunResult,
    *,
    n_reflections: int | None,
    filename_root: str | None,
    start_time: float | None,
    data_name: str | None = None,
    frac_coords_override: np.ndarray | None = None,
    filter_hydrogens: bool = False,
) -> tuple[DASHCifWriter, str, float]:
    """Build the result CIF writer, output filename and best chi-squared value.

    Args:
        crystal: crystal supplying lattice, symmetry, metadata and Z-matrix atoms.
        result: Run result containing candidate states and preferred orientation.
        n_reflections: Requested reflection count; clamped to available reflections.
        filename_root: Optional filename prefix; defaults to the crystal name.
        start_time: Optional run start timestamp for the elapsed-minutes suffix.
        data_name: Optional data-block name; defaults to the output filename.
        frac_coords_override: Optional fractional coordinates replacing geometry.
        filter_hydrogens: Whether hydrogen atoms are omitted from the structure.

    Returns:
        Tuple of the configured CIF writer, output filename and best chi-squared value.
    """
    best_state = _select_best_result_state(result)
    n_reflections = _clamp_reflection_count(crystal, n_reflections)
    best_frac_coords = _best_asymmetric_coordinates(
        crystal, best_state, frac_coords_override
    )
    species, occupancies, atom_names = _collect_result_atoms(
        crystal, filter_hydrogens=filter_hydrogens
    )
    output_structure = _build_output_structure(
        crystal,
        species=species,
        occupancies=occupancies,
        frac_coords=best_frac_coords,
    )
    z_prime = _derive_z_prime(species, len(crystal.zmatrices))
    filename, resolved_data_name = _resolve_result_cif_names(
        crystal,
        result,
        best_state,
        n_reflections=n_reflections,
        filename_root=filename_root,
        start_time=start_time,
        data_name=data_name,
    )
    writer = _prepare_result_cif_writer(
        crystal,
        output_structure,
        comment=_build_result_comment(crystal, result, best_state),
        site_labels=_unique_site_labels(atom_names),
        preferred_orientation=best_state.preferred_orientation,
        z_prime=z_prime,
        data_name=resolved_data_name,
    )
    return writer, filename, best_state.best_chisqd


def write_best_result_cif(
    crystal: Crystal,
    result: RunResult,
    start_time: float | None = None,
    n_reflections: int | None = None,
    filename_root: str | None = None,
) -> Path:
    """Write a CIF of the best result in a run and return its path."""
    writer, filename, _ = _best_result_cif_document(
        crystal,
        result,
        n_reflections=n_reflections,
        filename_root=filename_root,
        start_time=start_time,
    )
    writer.write_file(filename)
    return Path(filename)


class SwarmBestSource(Protocol):
    """Structural view of a swarm providing its best particle state."""

    crystal: Crystal
    n_swarms: int
    n_particles: int
    particle_best_position: np.ndarray
    best_chisqd: np.ndarray
    swarm_progress: list[Any]

    def get_new_external_internal(
        self, position: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert a swarm position vector to external/internal degrees of freedom."""


def _select_swarm_best_states(
    swarm: SwarmBestSource, *, one_for_each_subswarm: bool
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    """Select external/internal rows and chi-squared values for swarm result CIFs."""
    if not one_for_each_subswarm:
        external, internal = swarm.get_new_external_internal(
            swarm.particle_best_position
        )
        chisqd = swarm.best_chisqd
        best_chisqd = np.min(chisqd)
        best_mask = chisqd == best_chisqd
        selected_external = external[best_mask]
        selected_internal = internal[best_mask]
        if selected_external.shape[0] > 1:
            selected_external = selected_external[0]
            selected_internal = selected_internal[0]
        return (
            selected_external.reshape(1, -1),
            selected_internal.reshape(1, -1),
            [best_chisqd],
        )
    positions: list[np.ndarray] = []
    chisqd_values: list[Any] = []
    subswarm_size = swarm.n_particles // swarm.n_swarms
    for swarm_index in range(swarm.n_swarms):
        begin = swarm_index * subswarm_size
        end = (swarm_index + 1) * subswarm_size
        subswarm_positions = swarm.particle_best_position[begin:end]
        subswarm_chisqd = swarm.best_chisqd[begin:end]
        best_chisqd = np.min(subswarm_chisqd)
        best_positions = subswarm_positions[subswarm_chisqd == best_chisqd]
        if best_positions.shape[0] > 1:
            best_positions = best_positions[0].reshape(1, -1)
        positions.append(best_positions)
        chisqd_values.append(best_chisqd)
    external, internal = swarm.get_new_external_internal(np.vstack(positions))
    return external, internal, chisqd_values


def write_swarm_best_cifs(
    swarm: SwarmBestSource,
    n_reflections: int | None = None,
    one_for_each_subswarm: bool = True,
    filename_root: str | None = None,
    iteration: int | None = None,
    start_time: float | None = None,
) -> list[Path]:
    """Write CIFs of the best swarm results and return the written paths.

    When ``one_for_each_subswarm`` is true, one CIF is written for the best
    particle of every subswarm, with the suffix ``_swarm_<i>``; otherwise a
    single CIF is written for the globally best particle under ``_swarm_0``.
    ``iteration`` is the run/frame label stored on each result (defaulting to
    the swarm progress count), while ``n_reflections`` limits the reported
    reflection list.
    """
    external, internal, chisqd_list = _select_swarm_best_states(
        swarm, one_for_each_subswarm=one_for_each_subswarm
    )
    if filename_root is None:
        filename_root = swarm.crystal.name
    paths: list[Path] = []
    for i in range(external.shape[0]):
        result = RunResult(
            external=np.asarray(external[i]).reshape(1, -1),
            internal=np.asarray(internal[i]).reshape(1, -1),
            chisqd=np.atleast_1d(np.asarray(chisqd_list[i])),
            iteration=len(swarm.swarm_progress) if iteration is None else iteration,
        )
        if start_time is None:
            start_time = time.time()
        paths.append(
            write_best_result_cif(
                swarm.crystal,
                result,
                start_time,
                n_reflections,
                filename_root=filename_root + "_swarm_" + str(i),
            )
        )
    return paths


def _best_trajectory_series(
    result: RunResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract the best final particle's external, internal and chi-squared series."""
    trajectory = result.trajectories
    if trajectory is None:
        raise ValueError("result does not contain saved trajectories")
    best_particle = int(np.argmin(np.asarray(trajectory[-1][2])))
    external = np.vstack([np.asarray(frame[0])[best_particle] for frame in trajectory])
    internal = np.vstack([np.asarray(frame[1])[best_particle] for frame in trajectory])
    chisqd = np.asarray([np.asarray(frame[2])[best_particle] for frame in trajectory])
    return external, internal, chisqd


def trajectory_cif_frames(
    crystal: Crystal,
    result: RunResult,
    decimals: int = 3,
    filename_root: str | None = "plot",
) -> list[str]:
    """Build one CIF text per trajectory frame for the best particle."""
    external, internal, chisqd = _best_trajectory_series(result)
    frac = geometry.get_asymmetric_coords_from_numpy(
        crystal, external, internal, dtype=_geometry_dtype(external)
    )
    frac = np.around(frac, decimals)
    frames: list[str] = []
    for frame_index in range(frac.shape[0]):
        frame_result = RunResult(
            external=external[frame_index].reshape(1, -1),
            internal=internal[frame_index].reshape(1, -1),
            chisqd=chisqd[frame_index].reshape(1),
            iteration=frame_index,
        )
        writer, _, _ = _best_result_cif_document(
            crystal,
            frame_result,
            n_reflections=None,
            filename_root=filename_root,
            start_time=None,
            frac_coords_override=frac[frame_index : frame_index + 1],
            filter_hydrogens=crystal.ignore_H_atoms,
        )
        frames.append(str(writer))
    return frames
