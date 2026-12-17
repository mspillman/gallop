"""Typed CIF result and trajectory writers for GALLOP runs."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from pymatgen.core.structure import Structure

from gallop.core import geometry
from gallop.io.cif_writer import DASHCifWriter
from gallop.result import RunResult


def _geometry_dtype(coordinates: np.ndarray) -> torch.dtype:
    """Match geometry working precision to stored result coordinates."""
    return (
        torch.float64 if np.asarray(coordinates).dtype == np.float64 else torch.float32
    )


def _best_result_cif_document(
    crystal: Any,
    result: RunResult,
    *,
    n_reflections: int | None,
    filename_root: str | None,
    start_time: float | None,
    data_name: str | None = None,
    frac_coords_override: np.ndarray | None = None,
    filter_hydrogens: bool = False,
) -> tuple[DASHCifWriter, str, float]:
    """Build the result CIF writer, output stem and best chi-squared value."""
    external = result.external
    internal = result.internal
    chisqd_values = result.chisqd
    best_chisqd = float(np.min(chisqd_values))
    best_mask = chisqd_values == chisqd_values.min()
    best_external = external[best_mask]
    best_internal = internal[best_mask]
    run = result.iteration + 1
    if n_reflections is None:
        n_reflections = len(crystal.hkl)
    elif n_reflections > len(crystal.hkl):
        n_reflections = len(crystal.hkl)
    po_axis = result.po_axis
    po_factor = result.md_factor
    if frac_coords_override is not None:
        best_frac_coords = frac_coords_override
    else:
        best_crystal = copy.copy(crystal)
        best_crystal.ignore_H_atoms = False
        best_frac_coords = geometry.get_asymmetric_coords_from_numpy(
            best_crystal,
            best_external,
            best_internal,
            dtype=_geometry_dtype(best_external),
            verbose=False,
        )
    species: list[str] = []
    occus: list[float] = []
    for zmatrix in crystal.zmatrices:
        species += zmatrix.elements
        occus += zmatrix.occus.tolist()
    all_atom_names: list[str] = []
    for zmatrix in crystal.zmatrices:
        all_atom_names += zmatrix.atom_names
    if filter_hydrogens:
        keep = [index for index, symbol in enumerate(species) if symbol != "H"]
        species = [species[index] for index in keep]
        occus = [occus[index] for index in keep]
        all_atom_names = [all_atom_names[index] for index in keep]
    species_and_occus = [{species: occu} for species, occu in zip(species, occus)]
    element_counts = np.unique(np.asarray(species), return_counts=True)[1]
    reduced_formula = np.gcd.reduce(element_counts)
    z_prime = min(reduced_formula, len(crystal.zmatrices))
    site_labels = (
        all_atom_names if len(set(all_atom_names)) == len(all_atom_names) else None
    )
    output_structure = Structure(
        lattice=crystal.lattice,
        species=species_and_occus,
        coords=best_frac_coords[0][: len(species)],
    )
    ext_comment = "# GALLOP External Coords = " + ",".join(
        list(best_external[0].astype(str))
    )
    int_comment = "# GALLOP Internal Coords = " + ",".join(
        list(best_internal[0].astype(str))
    )
    comment = ext_comment + "\n" + int_comment
    if po_axis is not None and po_factor is not None:
        po = {
            "axis": po_axis,
            "magnitude": po_factor[best_mask][0],
        }
    else:
        po = None
    if (
        crystal.source is not None
        and crystal.source.lower() == "dash"
        and result.profile_chisqd is not None
    ):
        comment += "\n# Profile chisqd = " + str(np.around(result.profile_chisqd, 3))
    filename_root = crystal.name if filename_root is None else filename_root
    if start_time is not None:
        filename = (
            f"{filename_root}_{run:04d}_{best_chisqd:.3f}_chisqd_"
            f"{n_reflections}_refs_{(time.time() - start_time) / 60:.1f}_mins.cif"
        )
    else:
        filename = (
            f"{filename_root}_{run:04d}_{best_chisqd:.3f}_chisqd_"
            f"{n_reflections}_refs.cif"
        )
    writer = DASHCifWriter(
        output_structure,
        space_group=crystal.space_group,
        comment=comment,
        site_labels=site_labels,
        PO=po,
        wavelength=crystal.wavelength,
        Z_prime=z_prime,
        temperature=crystal.temperature,
        data_name=data_name or filename,
    )
    return writer, filename, best_chisqd


def write_best_result_cif(
    crystal: Any,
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

    Crystal: Any
    n_swarms: int
    n_particles: int
    particle_best_position: np.ndarray
    best_chisqd: np.ndarray
    swarm_progress: list[Any]

    def get_new_external_internal(
        self, position: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert a swarm position vector to external/internal degrees of freedom."""


def write_swarm_best_cifs(
    swarm: SwarmBestSource,
    n_reflections: int | None = None,
    one_for_each_subswarm: bool = True,
    filename_root: str | None = None,
    run: int | None = None,
    start_time: float | None = None,
) -> list[Path]:
    """Write CIFs of the best swarm results and return the written paths.

    When ``one_for_each_subswarm`` is true, one CIF is written for the best
    particle of every subswarm, with the suffix ``_swarm_<i>``; otherwise a
    single CIF is written for the globally best particle under ``_swarm_0``.
    """
    if not one_for_each_subswarm:
        external, internal = swarm.get_new_external_internal(
            swarm.particle_best_position
        )
        chisqd = swarm.best_chisqd
        external = external[chisqd == chisqd.min()]
        internal = internal[chisqd == chisqd.min()]
        if external.shape[0] > 1:
            external = external[0]
            internal = internal[0]
        chisqd_list = [chisqd.min()]
        external = external.reshape(1, -1)
        internal = internal.reshape(1, -1)
    else:
        positions: list[np.ndarray] = []
        chisqd_list = []
        subswarm = swarm.n_particles // swarm.n_swarms
        for i in range(swarm.n_swarms):
            begin = i * subswarm
            end = (i + 1) * subswarm
            swarm_best_pos = swarm.particle_best_position[begin:end]
            swarm_chisqd = swarm.best_chisqd[begin:end]
            best_pos = swarm_best_pos[swarm_chisqd == swarm_chisqd.min()]
            # If more than one particle has the same chisqd, only save one.
            if best_pos.shape[0] > 1:
                best_pos = best_pos[0].reshape(1, -1)
            best_chisqd = swarm_chisqd.min()
            positions.append(best_pos)
            chisqd_list.append(best_chisqd)
        positions_arr = np.vstack(positions)
        external, internal = swarm.get_new_external_internal(positions_arr)
    if filename_root is None:
        filename_root = swarm.Crystal.name
    paths: list[Path] = []
    for i in range(external.shape[0]):
        result = RunResult(
            external=np.asarray(external[i]).reshape(1, -1),
            internal=np.asarray(internal[i]).reshape(1, -1),
            chisqd=np.atleast_1d(np.asarray(chisqd_list[i])),
            iteration=len(swarm.swarm_progress) if run is None else run,
        )
        if start_time is None:
            start_time = time.time()
        paths.append(
            write_best_result_cif(
                swarm.Crystal,
                result,
                start_time,
                n_reflections,
                filename_root=filename_root + "_swarm_" + str(i),
            )
        )
    return paths


def trajectory_cif_frames(
    crystal: Any,
    result: RunResult,
    decimals: int = 3,
    filename_root: str | None = "plot",
) -> list[str]:
    """Build one CIF text per trajectory frame for the best particle."""
    trajectory = result.trajectories
    if trajectory is None:
        raise ValueError("result does not contain saved trajectories")
    best_particle = int(np.argmin(np.asarray(trajectory[-1][2])))
    external = np.vstack([np.asarray(frame[0])[best_particle] for frame in trajectory])
    internal = np.vstack([np.asarray(frame[1])[best_particle] for frame in trajectory])
    chisqd = np.asarray([np.asarray(frame[2])[best_particle] for frame in trajectory])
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
