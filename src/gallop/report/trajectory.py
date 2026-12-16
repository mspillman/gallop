"""
Build per-iteration CIF frames for trajectory animations.
"""

from typing import Any
import glob
import os

import numpy as np

from gallop.core import geometry
from gallop.api.results import RunResult
from .cif import save_CIF_of_best_result


def get_multiple_CIFs_from_trajectory(
    Crystal: Any,
    result: Any,
    decimals: int = 3,
    filename_root: str | None = "plot",
) -> list[str]:
    """Build one CIF text per trajectory frame for the best particle."""
    trajectory = result.trajectories
    if trajectory is None:
        raise ValueError("result does not contain saved trajectories")
    best_particle = np.argmin(trajectory[-1][2])

    external = []
    internal = []
    chisqd = []
    for t in trajectory:
        external.append(t[0][best_particle])
        internal.append(t[1][best_particle])
        chisqd.append(t[2][best_particle])

    external = np.vstack(external)
    internal = np.vstack(internal)
    chisqd = np.asarray(chisqd)
    frac = geometry.get_asymmetric_coords_from_numpy(Crystal, external, internal)
    frac = np.around(frac, decimals)
    save_CIF_of_best_result(
        Crystal,
        RunResult(
            external=external[0].reshape(1, -1),
            internal=internal[0].reshape(1, -1),
            chisqd=chisqd[0].reshape(1),
            iteration=0,
        ),
        filename_root=filename_root,
    )

    lines = []
    atom_labels = []
    atom_index = 1e6
    with open(glob.glob("plot*.cif")[0], "r") as init_cif:
        for i, line in enumerate(init_cif):
            splitline = list(filter(None, line.strip().split(" ")))
            if splitline[0] != "H":
                lines.append(line)
                if i >= atom_index:
                    atom_labels.append([splitline[0:3]] + [[splitline[-1]]])
            elif not Crystal.ignore_H_atoms:
                lines.append(line)
                if i >= atom_index:
                    atom_labels.append([splitline[0:3]] + [[splitline[-1]]])
            if "_atom_site_occupancy" in line:
                atom_index = i + 1
        init_cif.close()
    os.remove(glob.glob("plot*.cif")[0])
    header = lines[:atom_index]

    cifs = []
    for f in frac.astype(str).tolist():
        atoms = []
        for i, atom in enumerate(f):
            atoms.append(" ".join(atom_labels[i][0] + atom + atom_labels[i][1]) + "\n")

        cifs.append(" ".join(header) + " ".join(atoms))

    return cifs
