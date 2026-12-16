"""Typed CIF result and trajectory writers for GALLOP runs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pymatgen.core

from gallop.core import geometry
from gallop.io.cif import DASHCifWriter


def _best_result_cif_document(
    crystal: Any,
    result: Any,
    *,
    n_reflections: int | None,
    filename_root: str | None,
    start_time: float | None,
    data_name: str | None = None,
    frac_coords_override: np.ndarray | None = None,
) -> tuple[DASHCifWriter, str, float]:
    """Build the result CIF writer, output stem and best chi-squared value."""
    external = result.external
    internal = result.internal
    chisqd_values = result.chisqd
    best_chisqd = float(np.min(chisqd_values))
    run = result.iteration + 1
    if n_reflections is None:
        n_reflections = len(crystal.hkl)
    elif n_reflections > len(crystal.hkl):
        n_reflections = len(crystal.hkl)
    po_axis = result.po_axis
    po_factor = result.md_factor
    ignore_h_setting = crystal.ignore_H_atoms
    crystal.ignore_H_atoms = False
    try:
        if frac_coords_override is not None:
            best_frac_coords = frac_coords_override
        else:
            best_frac_coords = geometry.get_asymmetric_coords_from_numpy(
                crystal,
                external[chisqd_values == chisqd_values.min()],
                internal[chisqd_values == chisqd_values.min()],
                verbose=False,
            )
    finally:
        crystal.ignore_H_atoms = ignore_h_setting
    species: list[str] = []
    occus: list[float] = []
    for zmatrix in crystal.zmatrices:
        species += zmatrix.elements
        occus += zmatrix.occus.tolist()
    species_and_occus = [{species: occu} for species, occu in zip(species, occus)]
    element_counts = np.unique(np.asarray(species), return_counts=True)[1]
    reduced_formula = np.gcd.reduce(element_counts)
    z_prime = min(reduced_formula, len(crystal.zmatrices))
    all_atom_names: list[str] = []
    for zmatrix in crystal.zmatrices:
        all_atom_names += zmatrix.atom_names
    site_labels = (
        all_atom_names if len(set(all_atom_names)) == len(all_atom_names) else None
    )
    output_structure = pymatgen.core.Structure(
        lattice=crystal.lattice,
        species=species_and_occus,
        coords=best_frac_coords[0][: len(species)],
    )
    ext_comment = "# GALLOP External Coords = " + ",".join(
        list(external[chisqd_values == chisqd_values.min()][0].astype(str))
    )
    int_comment = "# GALLOP Internal Coords = " + ",".join(
        list(internal[chisqd_values == chisqd_values.min()][0].astype(str))
    )
    comment = ext_comment + "\n" + int_comment
    if po_axis is not None and po_factor is not None:
        po = {
            "axis": po_axis,
            "magnitude": po_factor[chisqd_values == chisqd_values.min()][0],
        }
    else:
        po = None
    if crystal.source.lower() == "dash" and result.profile_chisqd is not None:
        comment += "\n# Profile chisqd = " + str(np.around(result.profile_chisqd, 3))
    sg_number = (
        crystal.original_sg_number
        if crystal.original_sg_number is not None
        else crystal.sg_number
    )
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
        symprec=1e-12,
        sg_number=sg_number,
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
    result: Any,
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


def trajectory_cif_frames(
    crystal: Any,
    result: Any,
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
    ignore_h_setting = crystal.ignore_H_atoms
    crystal.ignore_H_atoms = False
    try:
        frac = geometry.get_asymmetric_coords_from_numpy(crystal, external, internal)
    finally:
        crystal.ignore_H_atoms = ignore_h_setting
    frac = np.around(frac, decimals)
    from gallop.api.results import RunResult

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
        )
        frames.append(str(writer))
    return frames
