# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""Initial particle sampling for the swarm optimiser.

Sampling owns the seeded Latin-hypercube layout, Haar-uniform quaternion
draws and the optional Mogul Distribution Bias (MDB) torsion KDE resampling.
All random draws come from numpy's global RNG state so ``seed_everything``
reproduces the initial swarm.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import tqdm
from scipy.stats import gaussian_kde, qmc

from gallop.optim.swarm_representation import DofCounts

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class InitialPositions:
    """Sampled initial DoF and the cached torsion distributions used for them."""

    external: np.ndarray
    internal: np.ndarray
    distributions: np.ndarray | None


def haar_quaternions(rng: np.random.Generator, n: int) -> np.ndarray:
    """n quaternions, Haar-uniform on S^3 (Marsaglia), LHC-stratified in 3D."""
    u = qmc.LatinHypercube(3, rng=rng).random(n)
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    s1 = np.sqrt(1.0 - u1)
    s2 = np.sqrt(u1)
    return np.stack(
        [
            s1 * np.sin(2 * np.pi * u2),
            s1 * np.cos(2 * np.pi * u2),
            s2 * np.sin(2 * np.pi * u3),
            s2 * np.cos(2 * np.pi * u3),
        ],
        axis=1,
    )


def read_mdb_distributions(mdb_path: Any) -> np.ndarray:
    """Parse torsion-angle histogram rows from a DASH ``.dbf`` MDB file."""
    distributions = []
    with open(mdb_path) as dbf:
        for line in dbf:
            tokens = line.strip().split(" ")
            if tokens[1] == "MDB":
                distributions.append([int(x) for x in tokens[-18:]])
            elif tokens[1] == "LBUB" and tokens[2] == "-180.00000":
                distributions.append([10] * 19)
    return np.array(distributions)


def _sample_latin_subswarm(
    counts: DofCounts,
    *,
    subswarm: int,
    child_seeds: list[np.random.SeedSequence] | None,
    j: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one Latin-hypercube subswarm block (Haar or legacy rotations)."""
    total_pos = counts.n_pos
    total_rot = counts.n_rot
    total_tors = counts.n_tors
    if child_seeds is not None:
        rng = np.random.default_rng(child_seeds[j])
        lhc = qmc.LatinHypercube(int(total_pos + total_tors), rng=rng)
        all_dof = lhc.random(subswarm)
        pos = all_dof[:, :total_pos]
        tor = (all_dof[:, total_pos:] - 0.5) * 2.0 * np.pi
        rot = np.hstack(
            [haar_quaternions(rng, subswarm) for _ in range(total_rot // 4)]
        )
        return np.hstack([pos, rot]), tor
    lhc = qmc.LatinHypercube(int(total_pos + total_rot + total_tors))
    all_dof = lhc.random(subswarm)
    external = all_dof[:, : total_pos + total_rot]
    pos = external[:, :total_pos]
    rot = external[:, total_pos:]
    tor = all_dof[:, total_pos + total_rot :]
    rot -= 0.5
    rot *= 2.0  # Rotation to range [-1,1]
    tor -= 0.5
    tor *= 2.0 * np.pi  # Torsions to range [-pi,pi]
    return np.hstack([pos, rot]), tor


def _sample_uniform_subswarm(
    counts: DofCounts, *, subswarm: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one uniform subswarm block (legacy torsion range preserved)."""
    tot_external = counts.n_pos + counts.n_rot
    total_tors = counts.n_tors
    rand_ext = np.random.uniform(-1, 1, size=(subswarm, tot_external))
    rand_int = np.random.uniform(-1, 1, size=(subswarm, total_tors))
    return rand_ext, rand_int


def _resample_torsions_with_mdb(
    internal: np.ndarray, distributions: np.ndarray
) -> np.ndarray:
    """Resample torsion columns from per-torsion MDB kernel density estimates."""
    bins = np.linspace(0, np.pi, distributions.shape[1])
    kdes = []
    for torsion in distributions:
        angle_samples = []
        for i, t in enumerate(torsion):
            if t > 0:
                observed = np.linspace(bins[i] - (np.pi / 36), bins[i] + np.pi / 36, t)
                angle_samples.append(np.hstack([observed, -1 * observed]))
        samples = np.hstack(angle_samples)
        sin_cos_samples = np.vstack((np.sin(samples), np.cos(samples)))
        kde = gaussian_kde(sin_cos_samples, bw_method=None)
        kdes.append(kde)
    if internal.shape[1] != len(kdes):
        if len(kdes) < internal.shape[1]:
            logger.warning("Not enough MDBs for the number of torsions.")
        else:
            logger.warning("Too many MDBs for the number of torsions.")
        return internal
    new_internal = []
    for kde in kdes:
        resampled = kde.resample(internal.shape[0])
        new_internal.append(np.arctan2(resampled[0], resampled[1]))
    return np.vstack(new_internal).T


def sample_initial_positions(
    counts: DofCounts,
    *,
    n_particles: int,
    n_swarms: int,
    method: str,
    haar_init: bool,
    mdb: Any = None,
    distributions: np.ndarray | None = None,
) -> InitialPositions:
    """Sample initial external/internal DoF for all subswarms.

    ``method`` accepts ``"latin"`` or ``"uniform"``. ``mdb`` is a DASH ``.dbf``
    path whose torsion distributions are cached in the result; an existing
    ``distributions`` array is reused when no new path is supplied.
    """
    if method not in ["uniform", "latin"]:
        raise ValueError("method must be latin or uniform")
    subswarm = int(n_particles // n_swarms)
    init_external = []
    init_internal = []
    child_seeds = None
    if haar_init:
        child_seeds = np.random.SeedSequence(np.random.randint(0, 2**31 - 1)).spawn(
            int(n_swarms)
        )
    for j in tqdm.tqdm(range(int(n_swarms))):
        if method == "latin":
            ext_block, int_block = _sample_latin_subswarm(
                counts, subswarm=subswarm, child_seeds=child_seeds, j=j
            )
        else:
            ext_block, int_block = _sample_uniform_subswarm(counts, subswarm=subswarm)
        init_external.append(ext_block)
        init_internal.append(int_block)
    init_ext_arr = np.vstack(init_external)
    init_int_arr = np.vstack(init_internal)

    if mdb is not None or distributions is not None:
        logger.info("Using MDBs for initial torsion angles")
        if mdb is not None:
            distributions = read_mdb_distributions(mdb)
        if distributions is None:
            raise RuntimeError("MDB distributions were not loaded")
        init_int_arr = _resample_torsions_with_mdb(init_int_arr, distributions)
    return InitialPositions(
        external=init_ext_arr,
        internal=init_int_arr,
        distributions=distributions,
    )
