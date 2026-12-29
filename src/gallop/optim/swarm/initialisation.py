"""Initial particle sampling for the swarm optimiser.

Sampling owns the seeded Latin-hypercube layout, Haar-uniform quaternion
draws and the optional Mogul Distribution Bias (MDB) torsion KDE resampling.
All random draws come from numpy's global RNG state so ``seed_everything``
reproduces the initial swarm.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy.stats import gaussian_kde, qmc

from gallop.optim.swarm.representation import DofCounts

logger = logging.getLogger(__name__)

_MDB_BIN_COUNT = 18
_LBUB_START_ANGLE = "-180.00000"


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
    """Parse torsion-angle histogram rows from a DASH ``.dbf`` MDB file.

    All rows use one 18-bin histogram convention: MDB rows contribute their
    final 18 integer bin counts and valid LBUB rows contribute a uniform
    18-bin histogram. Blank and malformed lines are skipped with a warning.

    Args:
        mdb_path: Path to the DASH ``.dbf`` file.

    Returns:
        Integer array of shape ``(n_rows, 18)``, or shape ``(0, 0)`` when no
        valid rows are present.
    """
    distributions: list[list[int]] = []
    with open(mdb_path, encoding="utf-8") as dbf:
        for line_number, line in enumerate(dbf, start=1):
            tokens = line.split()
            if len(tokens) < 2:
                if tokens:
                    logger.warning(
                        "Skipping malformed MDB line %d in %s", line_number, mdb_path
                    )
                continue
            marker = tokens[1]
            if marker == "MDB":
                if len(tokens) < _MDB_BIN_COUNT + 2:
                    logger.warning(
                        "Skipping short MDB row at line %d in %s",
                        line_number,
                        mdb_path,
                    )
                    continue
                try:
                    distributions.append(
                        [int(value) for value in tokens[-_MDB_BIN_COUNT:]]
                    )
                except ValueError:
                    logger.warning(
                        "Skipping non-integer MDB row at line %d in %s",
                        line_number,
                        mdb_path,
                    )
            elif marker == "LBUB":
                if len(tokens) < 3 or tokens[2] != _LBUB_START_ANGLE:
                    logger.warning(
                        "Skipping malformed LBUB row at line %d in %s",
                        line_number,
                        mdb_path,
                    )
                    continue
                distributions.append([10] * _MDB_BIN_COUNT)
    if not distributions:
        return np.empty((0, 0), dtype=int)
    return np.array(distributions, dtype=int)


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
        n_lhc = int(total_pos + total_tors)
        all_dof = (
            qmc.LatinHypercube(n_lhc, rng=rng).random(subswarm)
            if n_lhc
            else np.empty((subswarm, 0), dtype=float)
        )
        pos = all_dof[:, :total_pos]
        tor = (all_dof[:, total_pos:] - 0.5) * 2.0 * np.pi
        if total_rot:
            rot = np.hstack(
                [haar_quaternions(rng, subswarm) for _ in range(total_rot // 4)]
            )
        else:
            rot = np.empty((subswarm, 0), dtype=float)
        return np.hstack([pos, rot]), tor
    n_lhc = int(total_pos + total_rot + total_tors)
    all_dof = (
        qmc.LatinHypercube(n_lhc).random(subswarm)
        if n_lhc
        else np.empty((subswarm, 0), dtype=float)
    )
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


def _mdb_bin_centres(n_bins: int) -> np.ndarray:
    """Return centres of ``n_bins`` equal-width histogram bins spanning [0, pi]."""
    if n_bins <= 0:
        return np.empty(0, dtype=float)
    bin_width = np.pi / n_bins
    return cast(np.ndarray, (np.arange(n_bins, dtype=float) + 0.5) * bin_width)


def _resample_torsions_with_mdb(
    internal: np.ndarray, distributions: np.ndarray
) -> np.ndarray:
    """Resample torsion columns from per-torsion MDB kernel density estimates.

    Each histogram column is a bin centre on the half-circle ``[0, pi]``; the
    synthetic observations spread across that bin's full equal width.
    """
    n_bins = distributions.shape[1]
    bin_centres = _mdb_bin_centres(n_bins)
    half_bin_width = np.pi / (2 * n_bins) if n_bins else 0.0
    kdes = []
    for torsion in distributions:
        angle_samples = []
        for i, t in enumerate(torsion):
            if t > 0:
                observed = np.linspace(
                    bin_centres[i] - half_bin_width,
                    bin_centres[i] + half_bin_width,
                    t,
                )
                angle_samples.append(np.hstack([observed, -1 * observed]))
        if not angle_samples:
            logger.warning("Skipping MDB row with no observations.")
            continue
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
    if not kdes:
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
    for j in range(int(n_swarms)):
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
