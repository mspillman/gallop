# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Provides a class for particle swarm.
"""

from typing import Any
import logging
import os
import time
import tqdm
import numpy as np
from scipy.stats import gaussian_kde
from scipy.stats import qmc

from gallop.report.cif import save_CIF_of_best_result

logger = logging.getLogger(__name__)


# Default wrapped-velocity clamp fraction: each non-quaternion component is
# limited to this fraction of its periodic range (scaled by `vmax`); quaternion
# components use the same fraction of their [-1, 1] span.
PSO_CLAMP_FRACTION = 0.10


# ---------------------------------------------------------------------------
# Optional particle-swarm behaviour for the torus/sphere geometry of the
# degrees of freedom. Each feature defaults on and can be disabled independently
# through the environment:
#
#   GALLOP_PSO_WRAP=0  use the original (sin, cos) circle representation for
#                      translations and torsions. The default stores angles as
#                      angles (one column per angular DoF), takes wrapped
#                      (minimal-image) differences in the PSO pull terms, and
#                      clamps vmax per DoF in native units at PSO_CLAMP_FRACTION
#                      (0.10) of the periodic range scaled by vmax: 0.10 turns
#                      for translations and 0.2*pi radians for torsions at
#                      vmax=1, plus 0.20*vmax per quaternion component.
#   GALLOP_PSO_QUAT=0  use plain component differences for quaternions. The
#                      default canonicalises the sign of best-position
#                      quaternions against the particle (-q is the same
#                      rotation, so the pull takes the short way) and projects
#                      quaternion velocity onto the tangent space at the
#                      particle, so radial motion discarded by renormalisation
#                      does not consume step budget.
#   GALLOP_PSO_HAAR=0  use Latin-hypercube sampling of the four quaternion
#                      components with an unseeded RNG. The default samples
#                      rotations Haar-uniformly on S^3 (Marsaglia, stratified
#                      by an LHC in 3D) and seeds the LHC from numpy's global
#                      RNG so seed_everything reproduces runs.
# ---------------------------------------------------------------------------


def _kabsch_residual(A: np.ndarray, B: np.ndarray) -> float:
    """Max residual of the best rigid fit of A onto B (A, B: (n,3))."""
    Ac, Bc = A.mean(0), B.mean(0)
    H = (A - Ac).T @ (B - Bc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.abs((A - Ac) @ R.T + Bc - B).max())


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Return the signed dihedral angle for four Cartesian points."""
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    m = np.cross(n1, b2 / np.maximum(np.linalg.norm(b2), 1e-12))
    return np.arctan2(np.dot(m, n2), np.dot(n1, n2))


def _mirror_representable(
    cart: np.ndarray,
    bond: np.ndarray,
    ang: np.ndarray,
    tor: np.ndarray,
    refinable: set[int],
) -> bool:
    """Can this fragment's shape represent its own mirror?

    The crystal is invariant under every space-group operation, so an
    operation can act on a fragment's placement only if the resulting shape is
    reachable. Inverting/reflecting the shape requires negating every dihedral,
    so:
      * fewer than 3 atoms (a point/line)  -> always representable
      * rigid fragment                     -> mirror is a rotation iff the
                                              reflected shape is congruent
      * flexible fragment                  -> the fixed (non-refinable)
                                              dihedrals must all be 0 or pi, so
                                              that negating them is a no-op
    """
    cart = np.asarray(cart, dtype=np.float64).reshape(-1, 3)
    if cart.shape[0] < 3:
        return True
    n_geom = len(bond)
    fixed = [a for a in range(3, min(n_geom, cart.shape[0])) if a not in refinable]
    # a dihedral only exists if its three parents do
    fixed = [
        a for a in fixed if max(int(bond[a]), int(ang[a]), int(tor[a])) < cart.shape[0]
    ]
    if len(fixed) > 0 and len(refinable) > 0:
        for a in fixed:
            d = abs(
                float(
                    _dihedral(
                        cart[int(tor[a])],
                        cart[int(ang[a])],
                        cart[int(bond[a])],
                        cart[a],
                    )
                )
            )
            if min(abs(d), abs(d - np.pi)) > 1e-3:
                return False
    return _kabsch_residual(cart * np.array([1.0, 1.0, -1.0]), cart) < 1e-3


def _wrapped_norm(t: np.ndarray) -> np.ndarray:
    """Component-wise wrapped L2 norm of fractional translations (...,3)."""
    return np.linalg.norm(t - np.round(t), axis=-1)


def _haar_quaternions(rng: np.random.Generator, n: int) -> np.ndarray:
    """n quaternions, Haar-uniform on S^3 (Marsaglia), stratified by an LHC
    in 3D so the coverage stays quasi-random like the rest of the sampling."""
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


# ---------------------------------------------------------------------------
# Space-group (ASU) canonicalisation of the particle placements.
#
# The structural DoF are per fragment: a fractional translation, a quaternion,
# and torsions. The crystal is invariant under its space-group operations, so
# the placement (t, q) and  (W t + w, W o q)  describe the SAME crystal, with
# identical torsions. Only operations whose rotational part is proper (det +1)
# qualify: an improper operation would map the fragment to its mirror image,
# which this (chirality-locked) Z-matrix parametrisation cannot represent.
#
# Without canonicalisation, particles that represent the same crystal can sit at
# parameter-distant placements, so the PSO pulls them around each other, and the
# same solution can be counted several times. This maps every placement onto a
# single deterministic representative, exactly as the translations are already
# wrapped into the cell.
#
#   GALLOP_PSO_ASU=0  revert: keep whatever placement the local run returned.
#            (the module helpers below and the _canonicalise_external call).
# ---------------------------------------------------------------------------
def _rotation_matrices_np(q: np.ndarray) -> np.ndarray:
    """Pipeline convention: get_rotation_matrices(q) = conv(q)^T.

    q: (N, 4). Returns (N, 3, 3) with x_placed = s @ R + p.
    """
    a, b, c, d = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    conv = np.stack(
        [
            np.stack(
                [1 - 2 * (c * c + d * d), 2 * (b * c - d * a), 2 * (b * d + c * a)],
                axis=1,
            ),
            np.stack(
                [2 * (b * c + d * a), 1 - 2 * (b * b + d * d), 2 * (c * d - b * a)],
                axis=1,
            ),
            np.stack(
                [2 * (b * d - c * a), 2 * (c * d + b * a), 1 - 2 * (b * b + c * c)],
                axis=1,
            ),
        ],
        axis=1,
    )
    return np.swapaxes(conv, 1, 2)


def _quat_from_rotation_matrices_np(R: np.ndarray) -> np.ndarray:
    """Inverse of _rotation_matrices_np (robust to all traces)."""
    M = np.swapaxes(R, 1, 2)  # back to conv(q)
    n = M.shape[0]
    out = np.zeros((n, 4))
    tr = M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2]
    big = tr > 0
    if big.any():
        w = 0.5 * np.sqrt(np.maximum(1 + tr[big], 0.0))
        out[big, 0] = w
        out[big, 1] = (M[big, 2, 1] - M[big, 1, 2]) / (4 * w)
        out[big, 2] = (M[big, 0, 2] - M[big, 2, 0]) / (4 * w)
        out[big, 3] = (M[big, 1, 0] - M[big, 0, 1]) / (4 * w)
    rest = ~big
    if rest.any():
        rows_rest = np.where(rest)[0]
        Mr = M[rest]
        idx = np.argmax([Mr[:, 0, 0], Mr[:, 1, 1], Mr[:, 2, 2]], axis=0)
        for k in range(3):
            sel = idx == k
            if not sel.any():
                continue
            Ms = Mr[sel]
            if k == 0:
                x = 0.5 * np.sqrt(
                    np.maximum(1 + Ms[:, 0, 0] - Ms[:, 1, 1] - Ms[:, 2, 2], 0)
                )
                x = np.where(x < 1e-9, 1e-9, x)
                v = np.stack(
                    [
                        (Ms[:, 2, 1] - Ms[:, 1, 2]) / (4 * x),
                        x,
                        (Ms[:, 0, 1] + Ms[:, 1, 0]) / (4 * x),
                        (Ms[:, 0, 2] + Ms[:, 2, 0]) / (4 * x),
                    ],
                    axis=1,
                )
            elif k == 1:
                y = 0.5 * np.sqrt(
                    np.maximum(1 - Ms[:, 0, 0] + Ms[:, 1, 1] - Ms[:, 2, 2], 0)
                )
                y = np.where(y < 1e-9, 1e-9, y)
                v = np.stack(
                    [
                        (Ms[:, 0, 2] - Ms[:, 2, 0]) / (4 * y),
                        (Ms[:, 0, 1] + Ms[:, 1, 0]) / (4 * y),
                        y,
                        (Ms[:, 1, 2] + Ms[:, 2, 1]) / (4 * y),
                    ],
                    axis=1,
                )
            else:
                z = 0.5 * np.sqrt(
                    np.maximum(1 - Ms[:, 0, 0] - Ms[:, 1, 1] + Ms[:, 2, 2], 0)
                )
                z = np.where(z < 1e-9, 1e-9, z)
                v = np.stack(
                    [
                        (Ms[:, 1, 0] - Ms[:, 0, 1]) / (4 * z),
                        (Ms[:, 0, 2] + Ms[:, 2, 0]) / (4 * z),
                        (Ms[:, 1, 2] + Ms[:, 2, 1]) / (4 * z),
                        z,
                    ],
                    axis=1,
                )
            out[rows_rest[sel]] = v
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(nrm, 1e-12)


def _wrap_frac(t: np.ndarray) -> np.ndarray:
    """Fractional translations into [0,1) (equivalent mod 1)."""
    return t - np.floor(t)


def _frames_from_points(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Orthonormal basis (N,3,3) with columns built from three point sets."""
    e1 = p1 - p0
    e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = p2 - p0
    e2 = e2 - (e2 * e1).sum(axis=1, keepdims=True) * e1
    e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-12)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=2)


class Swarm(object):
    def __init__(
        self,
        Crystal: Any,
        n_particles: int = 10000,
        n_swarms: int = 10,
        particle_best_position: np.ndarray | None = None,
        best_chi_2: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
        position: np.ndarray | None = None,
        best_subswarm_chi2: list[float] | None = None,
        inertia: str | float = "ranked",
        c1: float = 1.5,
        c2: float = 1.5,
        inertia_bounds: tuple[float, float] = (0.4, 0.9),
        use_matrix: bool = True,
        limit_velocity: bool = True,
        global_update: bool = False,
        global_update_freq: int = 10,
        vmax: float = 1,
    ) -> None:
        """
        Class for the particle swarm optimiser used in GALLOP.

        Args:
            Crystal (class): GALLOP structure object
            n_particles (int, optional): The number of particles to optimise.
                Defaults to 10000.
            n_swarms (int, optional): The number of independent swarms which
                are represented by the n_particles. Defaults to 20.
            particle_best_position (numpy array, optional): the best position
                on the hypersurface obtained by each particle. Defaults to None.
            best_chi_2 (numpy array, optional): The best chi_2 obtained by each
                particle. Defaults to None.
            velocity (numpy array, optional): The current velocity of the
                particles. Defaults to None.
            position (numpy array, optional): The current position of the
                particles. Defaults to None.
            best_subswarm_chi2 (list, optional): The best chi_2 found in each
                subswarm. Defaults to [].
            inertia (float or str, optional): The inertia to use in the velocity
                update. If random, sample the inertia from a uniform
                distribution. If "ranked", then solutions ranked in order of
                increasing chisqd. Lowest chi2 assigned lowest inertia, as defined
                by bounds in inertia_bounds. Defaults to "ranked".
            c1 (int, optional): c1 (social) parameter in PSO equation.
                Defaults to 1.5
            c2 (int, optional): c2 (cognitive) parameter in PSO equation.
                Defaults to 1.5
            inertia_bounds (list, optional): The upper and lower bound of the
                values that inertia will take if inertia is set to "random" or
                "ranked".
                Defaults to [0.4,0.9].
            use_matrix (bool, optional): Take a different step size in every
                degree of freedom. Defaults to True.
            limit_velocity (bool, optional): Restrict velocities. In wrapped
                mode each component is limited to PSO_CLAMP_FRACTION (0.10) of
                its periodic range scaled by vmax; in sin/cos mode the old flat
                (-vmax, vmax) clamp is used. Defaults to True.
            global_update (bool, optional): If True, allow global updates (see
                below). Defaults to False.
            global_update_freq (int, optional): If using subswarms, it may be
                desirable to occasionally update all subswarms swarm as a single
                swarm to allow communication of information from different
                regions of the hypersurface. Setting this to an integer will
                activate the global update when:
                    run number % global_update_freq == 0 and run number > 0
                Defaults to 10.
            vmax (float, optional): Scale factor for the velocity limits when
                limit_velocity is True. Defaults to 1.0.
        """
        self.Crystal = Crystal
        self.particle_best_position = particle_best_position
        self.best_chi_2 = best_chi_2
        self.velocity = velocity
        self.position = position
        self.n_swarms = n_swarms
        if best_subswarm_chi2 is not None:
            self.best_subswarm_chi2 = best_subswarm_chi2
        else:
            self.best_subswarm_chi2 = []
        self.inertia = inertia
        self.c1 = c1
        self.c2 = c2
        self.inertia_bounds = inertia_bounds
        self.use_matrix = use_matrix
        self.swarm_progress = []
        self.limit_velocity = limit_velocity
        self.n_particles = n_particles
        self.best_low_res_chi_2 = None
        self.best_high_res_chi_2 = None
        self.global_update = global_update
        self.global_update_freq = global_update_freq
        self.vmax = vmax
        self.distributions = None

    def get_initial_positions(
        self, method: str = "latin", MDB: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate the initial starting points for a GALLOP attempt. The
        recommended method uses latin hypercube sampling which provides a
        more even coverage of the search space than random uniform sampling,
        which can produce clusters or leave regions unexplored.

        Args:
            method (str, optional): The sampling method to use. Can be one of
                "latin" or "uniform". Defaults to "latin".
            MDB (str, optional): Supply a DASH .dbf containing the Mogul
                Distribution Bias information for the Z-matrices used. They
                must have been entered into DASH in the same order used for
                GALLOP. Defaults to None.

        Returns:
            tuple: Tuple of numpy arrays containing the initial external and
            internal degrees of freedom
        """
        if self.Crystal.total_internal_degrees_of_freedom is None:
            self.Crystal.get_total_degrees_of_freedom()

        assert method in ["uniform", "latin"], "method must be latin or uniform"
        if self.n_particles % self.n_swarms != 0:
            logger.warning("n_particles should be divisible by n_swarms.")
            self.n_particles = self.n_swarms * (self.n_particles // self.n_swarms)
            logger.info("Setting n_particles to %s", self.n_particles)
        subswarm = int(self.n_particles // self.n_swarms)
        init_external = []
        init_internal = []

        total_pos = self.Crystal.total_position_degrees_of_freedom
        total_rot = self.Crystal.total_rotation_degrees_of_freedom
        tot_external = total_pos + total_rot
        total_tors = self.Crystal.total_internal_degrees_of_freedom
        # Separate hypercube for each subswarm
        # Implementation note:
        # the seeded-LHC + Haar-quaternion sampling branch below. The LHC seed
        # is drawn from numpy's global RNG state, so seed_everything makes the
        # initial swarm reproducible. Rotations are Haar-uniform instead of a
        # normalised 4-cube LHC.
        child_seeds = None
        if os.environ.get("GALLOP_PSO_HAAR", "1") != "0":
            child_seeds = np.random.SeedSequence(np.random.randint(0, 2**31 - 1)).spawn(
                int(self.n_swarms)
            )
        for j, _ in enumerate(tqdm.tqdm(range(int(self.n_swarms)))):
            if method == "latin":
                if child_seeds is not None:
                    rng = np.random.default_rng(child_seeds[j])
                    lhc = qmc.LatinHypercube(int(total_pos + total_tors), rng=rng)
                    all_dof = lhc.random(subswarm)
                    pos = all_dof[:, :total_pos]
                    tor = (all_dof[:, total_pos:] - 0.5) * 2.0 * np.pi
                    rot = np.hstack(
                        [
                            _haar_quaternions(rng, subswarm)
                            for _ in range(total_rot // 4)
                        ]
                    )
                    init_external.append(np.hstack([pos, rot]))
                    init_internal.append(tor)
                    continue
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
                init_external.append(np.hstack([pos, rot]))
                init_internal.append(tor)

            else:
                rand_ext = np.random.uniform(-1, 1, size=(subswarm, tot_external))
                rand_int = np.random.uniform(-1, 1, size=(subswarm, total_tors))
                init_external.append(rand_ext)
                init_internal.append(rand_int)

        init_external = np.vstack(init_external)
        init_internal = np.vstack(init_internal)

        if MDB is not None or self.distributions is not None:
            logger.info("Using MDBs for initial torsion angles")
            if MDB is not None:
                distributions = []
                with open(MDB) as dbf:
                    for line in dbf:
                        line = line.strip().split(" ")
                        if line[1] == "MDB":
                            distributions.append([int(x) for x in line[-18:]])
                        elif line[1] == "LBUB" and line[2] == "-180.00000":
                            distributions.append([10] * 19)
                dbf.close()
                distributions = np.array(distributions)
                self.distributions = distributions
            bins = np.linspace(0, np.pi, self.distributions.shape[1])
            kdes = []
            for torsion in self.distributions:
                samples = []
                for i, t in enumerate(torsion):
                    if t > 0:
                        observed = np.linspace(
                            bins[i] - (np.pi / 36), bins[i] + np.pi / 36, t
                        )
                        samples.append(np.hstack([observed, -1 * observed]))
                samples = np.hstack(samples)
                samples = np.vstack((np.sin(samples), np.cos(samples)))
                kde = gaussian_kde(samples, bw_method=None)
                kdes.append(kde)
            if init_internal.shape[1] != len(kdes):
                if len(kdes) < init_internal.shape[1]:
                    logger.warning("Not enough MDBs for the number of torsions.")
                else:
                    logger.warning("Too many MDBs for the number of torsions.")
            else:
                new_internal = []
                for k in kdes:
                    resampled = k.resample(init_internal.shape[0])
                    new_internal.append(np.arctan2(resampled[0], resampled[1]))
                new_internal = np.vstack(new_internal).T
                init_internal = new_internal
        return init_external, init_internal

    def update_best(self, chi_2: np.ndarray) -> None:
        """
        Update the swarm with the best position and chi_2 for each particle

        Args:
            chi_2 (numpy array): the most recently obtained chi_2 values
        """
        better = chi_2 < self.best_chi_2
        self.particle_best_position[better] = self.position[better]
        self.best_chi_2[better] = chi_2[better]

    def _wrap_mode(self) -> bool:
        """GALLOP_PSO_WRAP: angles-as-angles swarm state (default on)."""
        return os.environ.get("GALLOP_PSO_WRAP", "1") != "0"

    def _quat_mode(self) -> bool:
        """GALLOP_PSO_QUAT: quaternion sign canonicalisation + tangent-space
        velocity projection (default on)."""
        return os.environ.get("GALLOP_PSO_QUAT", "1") != "0"

    def _haar_mode(self) -> bool:
        """GALLOP_PSO_HAAR: Haar-uniform seeded initial sampling (default on)."""
        return os.environ.get("GALLOP_PSO_HAAR", "1") != "0"

    def _asu_mode(self) -> bool:
        """GALLOP_PSO_ASU: canonicalise particle placements into one
        space-group representative (default on)."""
        return os.environ.get("GALLOP_PSO_ASU", "1") != "0"

    def _perm_mode(self) -> bool:
        """GALLOP_PSO_PERM: also match *exactly-identical* fragments as an
        assignment, not just per-fragment space-group images (default OFF).

        The ASU rule handles the (SG)^k part of the invariance group; this adds
        the S_k part. Off by default; see gallop/optim/permutation.py for the
        exactness requirement: a fragment pair is interchangeable only when its
        internal geometry matches exactly (same connectivity refined to
        different shapes is refused).
        """
        return os.environ.get("GALLOP_PSO_PERM", "0") != "0"

    def _minimal_image_dispatch(
        self, ref_vec: np.ndarray, pos_vec: np.ndarray
    ) -> np.ndarray:
        """_minimal_image, optionally extended with the S_k assignment.

        Accumulates swap statistics in ``self._perm_stats`` when the flag is on,
        so callers can confirm that swapping actually occurred rather than only
        that the flag was enabled. The permutation flag is independent of the
        ASU flag: permutation is still applied when ASU canonicalisation is
        switched off, and the underlying minimal-image pass is used as its base.
        """
        if not self._perm_mode():
            return self._minimal_image(ref_vec, pos_vec)
        from gallop.optim import permutation as _perm

        stats = []
        out = _perm.permutation_minimal_image(self, ref_vec, pos_vec, stats=stats)
        if not hasattr(self, "_perm_stats"):
            self._perm_stats = dict(calls=0, swapped=0, particles=0, groups=[])
        self._perm_stats["calls"] += 1
        for st in stats:
            if "n_swapped" in st:
                self._perm_stats["swapped"] += st["n_swapped"]
                self._perm_stats["particles"] += st["n"]
            else:
                self._perm_stats["groups"] = st["group"]
        return out

    def _asu_setup(self) -> dict[str, Any]:
        """Cached space-group data for the placement canonicalisation.

        ops      - [(W (3,3), w (3,))] for the operations with proper rotation
                   part (improper ones would mirror the fragment shape, which
                   the parametrisation cannot represent)
        Linv     - lattice inverse (fractional = cartesian @ Linv)
        frags    - per fragment: (position cols, rotation cols or None, local
                   frame atoms s0, s1, s2 or None)
        """
        if getattr(self, "_asu_cache", None) is not None:
            return self._asu_cache
        S = self.Crystal
        aff = np.asarray(S.affine_matrices, dtype=np.float64).reshape(-1, 4, 4)
        ops = [
            (aff[k, :3, :3].copy(), aff[k, :3, 3].copy()) for k in range(aff.shape[0])
        ]
        proper = [k for k in range(aff.shape[0]) if np.linalg.det(aff[k, :3, :3]) > 0]
        Linv = np.asarray(S.lattice.inv_matrix, dtype=np.float64)
        n_pos_tot = S.total_position_degrees_of_freedom
        n_rot_tot = S.total_rotation_degrees_of_freedom
        frags = []
        # Implementation note: the rotation block starts after
        # ONE translation block in angle space, but after TWO (all sines, then
        # all cosines) in the original sin/cos layout - see
        # get_position_from_dof / get_new_external_internal. Hard-wiring
        # n_pos_tot here made WRAP=0 read the quaternions out of the
        # translation cosine columns.
        rot_col = n_pos_tot if self._wrap_mode() else 2 * n_pos_tot
        for i, zobj in enumerate(S.zmatrices):
            pos_cols = np.arange(3 * i, 3 * i + 3)
            if getattr(zobj, "degrees_of_freedom", 0) >= 7 and n_rot_tot:
                rot_cols = np.arange(rot_col, rot_col + 4)
                rot_col += 4
            else:
                rot_cols = None
            cart = getattr(zobj, "initial_cartesian_no_H", None)
            if cart is None:
                cart = getattr(zobj, "initial_cartesian", None)
            cart = None if cart is None else np.asarray(cart).reshape(-1, 3)
            s0 = s1 = s2 = None
            if cart is not None and cart.shape[0] >= 3:
                s0, s1, s2 = cart[0], cart[1], cart[2]
            elif cart is not None and cart.shape[0] == 1:
                s0 = cart[0]
            # per-fragment operation set: proper rotations always, improper
            # ones only when this fragment can represent its own mirror
            if cart is None:
                allowed = list(proper)
            else:
                ref = set(
                    np.asarray(getattr(zobj, "torsion_refinable_indices_no_H", [[]]))
                    .reshape(-1)
                    .tolist()
                )
                bond = np.asarray(getattr(zobj, "bond_connection_no_H", []))
                ang = np.asarray(getattr(zobj, "angle_connection_no_H", []))
                tor = np.asarray(getattr(zobj, "torsion_connection_no_H", []))
                achiral = (
                    bool(_mirror_representable(cart, bond, ang, tor, ref))
                    if len(bond)
                    else True
                )
                allowed = (
                    list(proper)
                    + ([] if achiral else [])
                    + (
                        [k for k in range(aff.shape[0]) if k not in proper]
                        if achiral
                        else []
                    )
                )
            frags.append(
                dict(
                    pos=pos_cols,
                    rot=rot_cols,
                    s0=s0,
                    s1=s1,
                    s2=s2,
                    n_atoms=0 if cart is None else cart.shape[0],
                    ops=allowed,
                )
            )
        self._asu_cache = dict(
            ops=ops,
            Linv=Linv,
            Lmat=np.linalg.inv(Linv),
            frags=frags,
            n_pos=n_pos_tot,
            n_rot=n_rot_tot,
        )
        return self._asu_cache

    def _placement_from_vec(
        self, vec: np.ndarray, frag: dict[str, Any], wrap: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """(turns, quaternion) of one fragment from a swarm position vector."""
        pos, rot = frag["pos"], frag["rot"]
        if wrap:
            t = np.asarray(vec)[:, pos] % 1.0
            q = None if rot is None else np.asarray(vec)[:, rot]
        else:
            # Implementation note: the sin/cos layout stores ALL
            # sines and then ALL cosines, so the cosine partner of fragment i is
            # at total_position + pos - NOT at len(pos) + pos. len(pos) is the
            # per-fragment count (3), so using it paired every fragment with
            # another fragment's columns whenever there was more than one.
            n_pos_tot = int(self.Crystal.total_position_degrees_of_freedom)
            t = (
                np.arctan2(np.asarray(vec)[:, pos], np.asarray(vec)[:, n_pos_tot + pos])
                / (2 * np.pi)
            ) % 1.0
            q = None if rot is None else np.asarray(vec)[:, rot]
        return t, q

    def _write_placement(
        self,
        vec: np.ndarray,
        frag: dict[str, Any],
        t: np.ndarray,
        q: np.ndarray | None,
        wrap: bool,
    ) -> None:
        """Write (turns, quaternion) back into a swarm position vector."""
        pos, rot = frag["pos"], frag["rot"]
        if wrap:
            vec[:, pos] = t % 1.0
        else:
            n_pos_tot = int(self.Crystal.total_position_degrees_of_freedom)
            ang = 2 * np.pi * (t % 1.0)
            vec[:, pos] = np.sin(ang)
            vec[:, n_pos_tot + pos] = np.cos(ang)
        if rot is not None and q is not None:
            vec[:, rot] = q

    def _fragment_images(
        self,
        t: np.ndarray,
        q: np.ndarray | None,
        frag: dict[str, Any],
        st: dict[str, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """All representable images of a fragment placement.

        t: (n,3) fractional turns; q: (n,4) or None. Returns (cand_t (m,n,3),
        cand_q (m,n,4) or None) - one entry per allowed space-group operation.
        """
        if frag["s0"] is None or (
            q is not None and (frag["s1"] is None or frag["s2"] is None)
        ):
            return None, None
        Linv, Lmat = st["Linv"], st["Lmat"]
        ops = [st["ops"][k] for k in frag.get("ops", range(len(st["ops"])))]
        if not ops:
            return None, None
        n = t.shape[0]
        cand_t, cand_q = [], []
        for W, w in ops:
            if q is None:
                off = frag["s0"] @ Linv
                cand_t.append(_wrap_frac(((off + t) @ W.T + w) - off))
                cand_q.append(None)
                continue
            qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            Rp = _rotation_matrices_np(qn)
            s_ = (frag["s0"], frag["s1"], frag["s2"])
            f = np.stack([(sj @ Rp) @ Linv + t for sj in s_], axis=1)
            cw = (f @ W.T + w) @ Lmat
            Bs = _frames_from_points(*[np.broadcast_to(sj, (n, 3)) for sj in s_])
            Bc = _frames_from_points(cw[:, 0], cw[:, 1], cw[:, 2])
            Rp_new = np.swapaxes(Bc @ np.swapaxes(Bs, 1, 2), 1, 2)
            p = cw[:, 0] - np.einsum(
                "nj,njk->nk", np.broadcast_to(s_[0], (n, 3)), Rp_new
            )
            cand_t.append(_wrap_frac(p @ Linv))
            cand_q.append(_quat_from_rotation_matrices_np(Rp_new))
        return (
            np.stack(cand_t, axis=0),
            None if cand_q[0] is None else np.stack(cand_q, axis=0),
        )

    def _minimal_image(
        self, ref_vec: np.ndarray, pos_vec: np.ndarray, st: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Reference vector with each fragment replaced by the representable
        image CLOSEST to pos_vec (per particle).

        This is the minimal-image rule: nothing is moved, the comparison is
        taken in the orbit of the reference, so a particle that already sits on
        an equivalent image of the reference feels (almost) no pull.
        """
        st = self._asu_setup()
        if not st["ops"]:
            return ref_vec
        wrap = self._wrap_mode()
        ref_vec = np.asarray(ref_vec, dtype=np.float64)
        pos_vec = np.asarray(pos_vec, dtype=np.float64)
        if ref_vec.ndim == 1:
            ref_vec = ref_vec.reshape(1, -1)
        n = pos_vec.shape[0]
        if ref_vec.shape[0] == 1 and n > 1:
            # one reference (e.g. the gbest) but each particle chooses its own
            # closest image, so the result is per-particle
            ref_vec = np.repeat(ref_vec, n, axis=0)
        out = np.array(ref_vec, copy=True)
        for frag in st["frags"]:
            if frag.get("ops") is None or len(frag.get("ops", [])) < 2:
                continue  # trivial orbit (e.g. P-1 molecule)
            t_p, q_p = self._placement_from_vec(pos_vec, frag, wrap)
            t_r, q_r = self._placement_from_vec(ref_vec, frag, wrap)
            ct, cq = self._fragment_images(t_r, q_r, frag, st)
            if ct is None:
                continue
            d = _wrapped_norm(ct - t_p[None, :, :])
            if cq is not None and q_p is not None:
                qpn = q_p / np.maximum(
                    np.linalg.norm(q_p, axis=1, keepdims=True), 1e-12
                )
                cqn = cq / np.maximum(np.linalg.norm(cq, axis=2, keepdims=True), 1e-12)
                dot = np.einsum("mnj,nj->mn", cqn, qpn)
                d = d + (2.0 - 2.0 * np.abs(dot))  # chord, sign-agnostic
            best = np.argmin(d, axis=0)
            idx = np.arange(n)
            # Implementation note: q and -q are the same
            # rotation, so write the reference in the PARTICLE's own cover.
            # Without this the reference can come back sign-flipped for ~half
            # the particles, and when GALLOP_PSO_QUAT=0 there is no sign fix in
            # the velocity update, so the pull is near full magnitude.
            cq_sel = None if cq is None else cq[best, idx].copy()
            if cq_sel is not None and q_p is not None:
                sgn = np.where(np.einsum("nj,nj->n", cq_sel, q_p) < 0.0, -1.0, 1.0)
                cq_sel *= sgn[:, None]
            self._write_placement(out, frag, ct[best, idx], cq_sel, wrap)
        return out

    def _canonicalise_external(
        self, external: np.ndarray | None, reference: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Map each particle's placement onto one space-group representative.

        The crystal is invariant under the operations whose rotational part is
        proper, so the whole asymmetric unit may be replaced by any of its
        images:  (t, q) -> (W t + w, W o q)  per fragment, with the SAME
        operation applied to every fragment of a particle (they move together -
        per-fragment operations would only be valid for independently placed
        molecules and would break bonded ones). Torsions are untouched.

        For every particle the operation whose image is closest to a reference
        placement is chosen (the swarm's best particle by default; distance to
        the cell origin when no reference is given). With a fixed reference this
        maps every representative of the same crystal onto the SAME parameters -
        that is the point: two particles describing one crystal stop being
        parameter-distant. The placement is refitted exactly from the fragment's
        local frame atoms and the quaternion double cover (q == -q) is pinned.
        """
        if not self._asu_mode():
            return external
        st = self._asu_setup()
        if external is None:
            return external
        ext = np.array(external, dtype=np.float64, copy=True)
        ref = None if reference is None else np.asarray(reference, dtype=np.float64)
        n = ext.shape[0]
        Linv, Lmat = st["Linv"], st["Lmat"]
        ops = st["ops"]
        # -- per fragment: choose the allowed operation whose image is closest
        # to the reference placement (or to the cell origin when no reference).
        # Each fragment keeps its own orbit - replacing a fragment by an image
        # of itself leaves the union of orbits (the crystal) unchanged.
        for frag in st["frags"]:
            pos, rot = frag["pos"], frag["rot"]
            ops_f = [ops[k] for k in frag.get("ops", range(len(ops)))]
            if (
                not ops_f
                or frag["s0"] is None
                or (rot is not None and (frag["s1"] is None or frag["s2"] is None))
            ):
                continue
            t = ext[:, pos]
            cand_t, cand_q, scores = [], [], []
            for W, w in ops_f:
                if rot is None:
                    off = frag["s0"] @ Linv
                    t_new = _wrap_frac(((off + t) @ W.T + w) - off)
                    q_new = None
                else:
                    q = ext[:, rot]
                    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
                    Rp = _rotation_matrices_np(q)
                    s_ = (frag["s0"], frag["s1"], frag["s2"])
                    f = np.stack([(sj @ Rp) @ Linv + t for sj in s_], axis=1)
                    cw = (f @ W.T + w) @ Lmat
                    Bs = _frames_from_points(
                        *[np.broadcast_to(sj, (n, 3)) for sj in s_]
                    )
                    Bc = _frames_from_points(cw[:, 0], cw[:, 1], cw[:, 2])
                    Rp_new = np.swapaxes(Bc @ np.swapaxes(Bs, 1, 2), 1, 2)
                    p = cw[:, 0] - np.einsum(
                        "nj,njk->nk", np.broadcast_to(s_[0], (n, 3)), Rp_new
                    )
                    t_new = _wrap_frac(p @ Linv)
                    q_new = _quat_from_rotation_matrices_np(Rp_new)
                cand_t.append(t_new)
                cand_q.append(q_new)
                if ref is not None and ref.ndim == 1:
                    d = t_new - ref[pos][None, :]
                else:
                    d = t_new
                scores.append(_wrapped_norm(d[:, None, :])[:, 0])
            cand_t = np.stack(cand_t, axis=0)
            scores = np.stack(scores, axis=0)
            best = np.argmin(scores, axis=0)
            idx = np.arange(n)
            ext[:, pos] = cand_t[best, idx]
            if rot is not None and cand_q[0] is not None:
                cand_q = np.stack(cand_q, axis=0)
                ext[:, rot] = cand_q[best, idx]

        # pin the quaternion double cover (q == -q): always, even when the
        # space group has no proper non-identity operation
        for k in range(st["n_rot"] // 4):
            cols = st["n_pos"] + 4 * k + np.arange(4)
            q = ext[:, cols]
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            sign = np.where(q[:, 0] < 0, -1.0, 1.0)
            ext[:, cols] = q * sign[:, None]
        return ext

    def _swarm_layout(self) -> tuple[np.ndarray | None, list[tuple[int, int]] | None]:
        """(col_period, quat_slices) describing the current position layout.

        col_period - per-column wrap period for the velocity differences:
        1.0 (turns) for translations, 2*pi for torsions, 0 for quaternions.
        None when GALLOP_PSO_WRAP is off.
        quat_slices - (start, end) column pairs of each quaternion block.
        None when GALLOP_PSO_QUAT is off.
        """
        wrap = self._wrap_mode()
        quat = self._quat_mode()
        if not wrap and not quat:
            return None, None
        if self.Crystal.total_position_degrees_of_freedom is None:
            self.Crystal.get_total_degrees_of_freedom()
        n_pos = self.Crystal.total_position_degrees_of_freedom
        n_rot = self.Crystal.total_rotation_degrees_of_freedom
        n_tors = self.Crystal.total_internal_degrees_of_freedom
        if wrap:
            width = n_pos + n_rot + n_tors
            offset = n_pos
        else:
            width = 2 * n_pos + n_rot + 2 * n_tors
            offset = 2 * n_pos
        col_period = None
        if wrap:
            col_period = np.zeros(width)
            col_period[:n_pos] = 1.0
            col_period[offset + n_rot :] = 2.0 * np.pi
        quat_slices = None
        if quat:
            quat_slices = [
                (offset + 4 * i, offset + 4 * (i + 1)) for i in range(n_rot // 4)
            ]
        return col_period, quat_slices

    def get_position_from_dof(
        self, external: np.ndarray, internal: np.ndarray
    ) -> np.ndarray:
        """
        Particle position values are unbounded, which can cause some issues
        with the swarm updates. This can be remedied in part by normalising
        all of the coordinates into the range -1 to +1.
        It also means that all of the coordinates will have the same range in
        the swarm, allowing easy comparison of exploration directions.

        For torsions, this is simple - merely take sin and cosine of the angles.
        For quaternions, ensuring that they are unit quaternions should do the
        trick.
        For the translations, this function uses the following:
            2 * ((translation % 1) - 0.5)

        Args:
            Crystal (class): GALLOP structure which holds information about
                which indices of external and internal correspond to
                translations and rotations
            external (numpy array): External degrees of freedom
            internal (numpy array): Internal degrees of freedom

        Returns:
            numpy array : The normalised and stacked positions of the particles.
                Order is translation, rotation, torsion
        """
        # Implementation note: in the default
        # angle-space mode the position is one column per DoF - translations in
        # fractional turns, quaternion components, torsions in radians.
        if self._wrap_mode():
            return self.get_position_from_dof_angles(external, internal)
        end_of_translations = self.Crystal.total_position_degrees_of_freedom
        n_quaternions = self.Crystal.total_rotation_degrees_of_freedom // 4
        translation = np.copy(external[:, :end_of_translations])
        translation = translation % 1  # Convert into range(0,1)
        translation *= 2 * np.pi  # Convert into range(0, 2pi)
        translation = np.hstack([np.sin(translation), np.cos(translation)])

        rotation = np.copy(external[:, end_of_translations:])
        rotation_list = []
        for i in range(n_quaternions):
            # Ensure quaternions are unit quaternions
            quaternion = rotation[:, (i * 4) : (i + 1) * 4]
            quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
            rotation_list.append(quaternion)
        rotation = np.hstack(rotation_list)
        # Take the sin and cos of the torsions, and stack everything.
        # Range for all parameters is now -1 to +1
        position = np.hstack(
            [translation, rotation, np.sin(internal), np.cos(internal)]
        )

        return position

    def get_new_external_internal(
        self, position: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert the swarm representation of position back to the external
        and internal degrees of freedom expected by GALLOP

        Args:
            position (numpy array): The internal swarm representation of the
                particle positions, where the positions and torsion angles have
                been projected onto the unit circle.

        Returns:
            tuple: Tuple of numpy arrays containing the external and internal
                degrees of freedom
        """
        total_position = self.Crystal.total_position_degrees_of_freedom
        total_rotation = self.Crystal.total_rotation_degrees_of_freedom
        total_torsional = self.Crystal.total_internal_degrees_of_freedom
        n_quaternions = total_rotation // 4
        # Implementation note: inverse of the
        # angle-space representation.
        if self._wrap_mode():
            return self.get_new_external_internal_angles(position)
        end_external = (2 * total_position) + total_rotation
        external = np.copy(position[:, :end_external])
        internal = np.copy(position[:, end_external:])
        # Reverse the normalisation of the particle position,
        # back to range 0 - 1
        pos_sines = external[:, :total_position]
        pos_cosines = external[:, total_position : 2 * total_position]
        # Can now use the inverse tangent to get positions in range -0.5, 0.5
        translations = np.arctan2(pos_sines, pos_cosines) / (2 * np.pi)

        rotations = external[:, 2 * total_position :]
        rotation_list = []
        for i in range(n_quaternions):
            # Ensure the quaternions are unit quaternions
            quaternion = rotations[:, (i * 4) : (i + 1) * 4]
            quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
            rotation_list.append(quaternion)
        rotations = np.hstack(rotation_list)

        external = np.hstack([translations, rotations])
        # Revert torsion representation back to angles using the inverse tangent
        internal = np.arctan2(
            internal[:, :total_torsional], internal[:, total_torsional:]
        )

        return external, internal

    def get_position_from_dof_angles(
        self, external: np.ndarray, internal: np.ndarray
    ) -> np.ndarray:
        """Swarm position in angle space (the GALLOP_PSO_WRAP default).

        One column per degree of freedom: translations in fractional turns
        (stored in [0,1)), quaternion components (normalised), torsions in
        radians (stored in [-pi, pi)). Halves the state width of the (sin,cos)
        representation and lets the velocity update take wrapped differences.
        """
        n_pos = self.Crystal.total_position_degrees_of_freedom
        n_rot = self.Crystal.total_rotation_degrees_of_freedom
        blocks = [np.mod(np.copy(external[:, :n_pos]), 1.0)]
        rotation = np.copy(external[:, n_pos : n_pos + n_rot])
        for i in range(n_rot // 4):
            quaternion = rotation[:, (i * 4) : (i + 1) * 4]
            quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
            blocks.append(quaternion)
        torsions = np.mod(np.copy(internal) + np.pi, 2 * np.pi) - np.pi
        blocks.append(torsions)
        return np.hstack(blocks)

    def get_new_external_internal_angles(
        self, position: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert the angle-space swarm state back to external/internal DoF.
        Inverse of get_position_from_dof_angles."""
        n_pos = self.Crystal.total_position_degrees_of_freedom
        n_rot = self.Crystal.total_rotation_degrees_of_freedom
        end_tors = position.shape[1] - self.Crystal.total_internal_degrees_of_freedom
        blocks = [np.mod(position[:, :n_pos], 1.0)]
        rotation = np.copy(position[:, n_pos:end_tors])
        for i in range(n_rot // 4):
            quaternion = rotation[:, (i * 4) : (i + 1) * 4]
            quaternion /= np.sqrt((quaternion**2).sum(axis=1)).reshape(-1, 1)
            blocks.append(quaternion)
        external = np.hstack(blocks)
        internal = np.mod(position[:, end_tors:] + np.pi, 2 * np.pi) - np.pi
        return external, internal

    def PSO_velocity_update(
        self,
        previous_velocity: np.ndarray,
        position: np.ndarray,
        particle_best_pos: np.ndarray,
        best_chi_2: np.ndarray,
        inertia: str | float | np.ndarray = "random",
        c1: float = 1.5,
        c2: float = 1.5,
        inertia_bounds: tuple[float, float] = (0.4, 0.9),
        use_matrix: bool = True,
        col_period: np.ndarray | None = None,
        quat_slices: list[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """
        Update the velocity of the particles in the swarm

        Args:
            previous_velocity (numpy array): Current velocity
            position (numpy array): Current position
            particle_best_pos (numpy array): Best position for each particle
            best_chi_2 (numpy array): Best chi_2 for each particle
            inertia (str, numpy array or float, optional): Inertia to use.
                If string, can be "random", "ranked" or "r_ranked".
                "random" sets a draw for each particle within inertia_bounds;
                "ranked" assigns inertia linearly between the bounds with the
                lowest inertia for the best particle; "r_ranked" reverses that
                ranking (highest inertia for the best particle). A per-particle
                numpy array or a float assigns the supplied inertia directly.
                Defaults to "random".
            c1 (float, optional): c1 (social) parameter in PSO equation.
                Defaults to 1.5.
            c2 (float, optional): c2 (cognitive) parameter in PSO equation.
                Defaults to 1.5.
            inertia_bounds (tuple, optional): The upper and lower bound of the
                values that inertia can take if inertia is "random", "ranked"
                or "r_ranked". Defaults to (0.4,0.9)
            use_matrix (bool, optional): Take a different step size in every
                degree of freedom. Defaults to True.
            col_period (numpy array, optional): Per-column periodic span used
                for wrapped (minimal-image) pull differences; non-positive
                entries mark non-periodic columns. Defaults to None.
            quat_slices (list of tuple, optional): (start, end) column slices of
                quaternion blocks. References are sign-canonicalised against the
                particle before differencing and the resulting quaternion
                velocity is projected onto the tangent space. Defaults to None.

        Returns:
            numpy array: The updated velocity of each particle
        """
        global_best_pos = particle_best_pos[best_chi_2 == best_chi_2.min()]
        if global_best_pos.shape[0] > 1:
            global_best_pos = global_best_pos[0]
        # Implementation note: compare against the
        # space-group image of each reference that is closest to the particle.
        # Nothing is moved, so a particle already sitting on an equivalent
        # image of the reference feels (almost) no pull, while genuinely
        # different crystals still pull normally.
        if (self._asu_mode() or self._perm_mode()) and position is not None:
            particle_best_pos = self._minimal_image_dispatch(
                particle_best_pos, position
            )
            global_best_pos = self._minimal_image_dispatch(global_best_pos, position)
        if not isinstance(inertia, float) and not isinstance(inertia, np.ndarray):
            if inertia.lower() == "random":
                inertia = np.random.uniform(
                    inertia_bounds[0],
                    inertia_bounds[1],
                    size=(previous_velocity.shape[0], 1),
                )
            elif inertia.lower() == "ranked":
                ranks = np.argsort(best_chi_2) + 1
                inertia = (
                    inertia_bounds[0]
                    + (ranks * (inertia_bounds[1] - inertia_bounds[0])) / ranks.shape[0]
                )
                inertia = inertia.reshape(-1, 1)
            elif inertia.lower() == "r_ranked":
                ranks = np.argsort(1 / best_chi_2) + 1
                inertia = (
                    inertia_bounds[0]
                    + (ranks * (inertia_bounds[1] - inertia_bounds[0])) / ranks.shape[0]
                )
                inertia = inertia.reshape(-1, 1)
            else:
                logger.warning("Unknown inertia type! %s", inertia)
                logger.warning("Setting inertia to 0.5")
                inertia = 0.5
        if use_matrix:
            R1 = np.random.uniform(0, 1, size=(position.shape[0], position.shape[1]))
            R2 = np.random.uniform(0, 1, size=(position.shape[0], position.shape[1]))
        else:
            R1 = np.random.uniform(0, 1, size=(position.shape[0], 1))
            R2 = np.random.uniform(0, 1, size=(position.shape[0], 1))

        # Implementation note: with col_period/quat_slices supplied,
        # take minimal-image (wrapped) differences on the angular columns, and
        # canonicalise the sign of the reference quaternions against the
        # particle before differencing (dot(ref, q) < 0 -> use -ref, since -q
        # represents the same rotation and gives the short-way pull).
        diff_g = global_best_pos - position
        diff_p = particle_best_pos - position
        if col_period is not None:
            cols = col_period > 0
            if cols.any():
                p = col_period[cols].reshape(1, -1)
                d = diff_g[:, cols]
                diff_g[:, cols] = d - p * np.round(d / p)
                d = diff_p[:, cols]
                diff_p[:, cols] = d - p * np.round(d / p)
        if quat_slices is not None:
            g2d = global_best_pos.ndim == 2
            for a, b in quat_slices:
                q = position[:, a:b]
                g_slice = global_best_pos[:, a:b] if g2d else global_best_pos[a:b]
                dot_g = (g_slice * q).sum(axis=1, keepdims=True)
                s = np.where(dot_g < 0, -1.0, 1.0)
                diff_g[:, a:b] = s * g_slice - position[:, a:b]
                dot_p = (particle_best_pos[:, a:b] * q).sum(axis=1, keepdims=True)
                s = np.where(dot_p < 0, -1.0, 1.0)
                diff_p[:, a:b] = s * particle_best_pos[:, a:b] - position[:, a:b]

        new_velocity = inertia * previous_velocity + c1 * R1 * diff_g + c2 * R2 * diff_p

        # Implementation note: project the quaternion
        # velocity onto the tangent space at the current particle quaternion.
        # Renormalisation would otherwise discard the radial component, wasting
        # part of the step budget; this makes the quaternion step a (chord-)
        # geodesic one. Uses the current position's quaternion, which is stored
        # unit-normalised in both representations.
        if quat_slices is not None:
            for a, b in quat_slices:
                q = position[:, a:b]
                q = q / np.sqrt((q**2).sum(axis=1, keepdims=True))
                v = new_velocity[:, a:b]
                new_velocity[:, a:b] = v - (v * q).sum(axis=1, keepdims=True) * q

        return new_velocity

    def get_new_velocities(
        self, global_update: bool = True, verbose: bool = True
    ) -> None:
        """
        Update the particle velocities using the PSO equations.
        Can either update all particles as a single swarm, or treat them as a
        set of independent swarms (or subswarms).

        Args:
            global_update (bool, optional): If True, update all of the particles
                as a single swarm. If False, then update n_swarms separately.
                Defaults to True.
            verbose (bool, optional): Print out if a global update is being
                performed. Defaults to True.
        """
        subswarm = self.n_particles // self.n_swarms
        # Implementation note: layout metadata
        # for the wrapped-difference and quaternion-canonicalisation options;
        # (None, None) when both are off, restoring the original arithmetic.
        col_period, quat_slices = self._swarm_layout()
        use_ranked_all = False
        if isinstance(self.inertia, str):
            if self.inertia.lower() == "ranked_all":
                ranks = np.argsort(self.best_chi_2) + 1
                ranked_inertia = (
                    self.inertia_bounds[0]
                    + (ranks * (self.inertia_bounds[1] - self.inertia_bounds[0]))
                    / ranks.shape[0]
                )
                ranked_inertia = ranked_inertia.reshape(-1, 1)
                use_ranked_all = True
        if global_update:
            if verbose:
                logger.info("Global")
            if use_ranked_all:
                self.velocity = self.PSO_velocity_update(
                    self.velocity,
                    self.position,
                    self.particle_best_position,
                    self.best_chi_2,
                    inertia=ranked_inertia,
                    c1=self.c1,
                    c2=self.c2,
                    inertia_bounds=self.inertia_bounds,
                    use_matrix=self.use_matrix,
                    col_period=col_period,
                    quat_slices=quat_slices,
                )
            else:
                self.velocity = self.PSO_velocity_update(
                    self.velocity,
                    self.position,
                    self.particle_best_position,
                    self.best_chi_2,
                    inertia=self.inertia,
                    c1=self.c1,
                    c2=self.c2,
                    inertia_bounds=self.inertia_bounds,
                    use_matrix=self.use_matrix,
                    col_period=col_period,
                    quat_slices=quat_slices,
                )
            for j in range(self.n_swarms):
                begin = j * subswarm
                end = (j + 1) * subswarm
                self.best_subswarm_chi2.append(self.best_chi_2[begin:end].min())
            self.swarm_progress.append(self.best_subswarm_chi2)
        else:
            subswarm_best = []
            for j in range(self.n_swarms):
                begin = j * subswarm
                end = (j + 1) * subswarm
                swarm_v = self.velocity[begin:end]
                swarm_pos = self.position[begin:end]
                swarm_best_pos = self.particle_best_position[begin:end]
                swarm_chi2 = self.best_chi_2[begin:end]
                if use_ranked_all:
                    swarm_ranked_inertia = ranked_inertia[begin:end]
                    new_vel = self.PSO_velocity_update(
                        swarm_v,
                        swarm_pos,
                        swarm_best_pos,
                        swarm_chi2,
                        inertia=swarm_ranked_inertia,
                        c1=self.c1,
                        c2=self.c2,
                        inertia_bounds=self.inertia_bounds,
                        use_matrix=self.use_matrix,
                        col_period=col_period,
                        quat_slices=quat_slices,
                    )
                else:
                    new_vel = self.PSO_velocity_update(
                        swarm_v,
                        swarm_pos,
                        swarm_best_pos,
                        swarm_chi2,
                        inertia=self.inertia,
                        c1=self.c1,
                        c2=self.c2,
                        inertia_bounds=self.inertia_bounds,
                        use_matrix=self.use_matrix,
                        col_period=col_period,
                        quat_slices=quat_slices,
                    )
                self.velocity[begin:end] = new_vel
                subswarm_best.append(swarm_chi2.min())
            self.best_subswarm_chi2 = subswarm_best
            self.swarm_progress.append(self.best_subswarm_chi2)

        if self.limit_velocity:
            if self._wrap_mode():
                # Per-DoF limits in native units at PSO_CLAMP_FRACTION of the
                # periodic range scaled by vmax: 0.10 turns for translations
                # and 0.2*pi radians for torsions at vmax=1; quaternion columns
                # use the same fraction of their [-1, 1] span (0.20*vmax).
                limit = np.where(
                    col_period > 0,
                    self.vmax * col_period * PSO_CLAMP_FRACTION,
                    2.0 * PSO_CLAMP_FRACTION * self.vmax,
                )
                np.clip(self.velocity, -limit, limit, out=self.velocity)
            else:
                unlimited = self.velocity
                self.velocity[unlimited > self.vmax] = self.vmax
                self.velocity[unlimited < -1 * self.vmax] = -1 * self.vmax

    def update_position(
        self,
        result: Any = None,
        external: np.ndarray | None = None,
        internal: np.ndarray | None = None,
        chi_2: np.ndarray | None = None,
        run: int | None = None,
        global_update: bool = False,
        verbose: bool = False,
        n_swarms: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Take a set of results from the minimisation algorithm and use
        them to generate a new set of starting points to be minimised. This
        will also update the internal swarm representation of position and
        velocity.

        Args:
            result (dict, optional): The result dict from a GALLOP minimise run.
                Defaults to None.
            external (numpy array, optional): If no result dict is supplied,
                then pass a numpy array of the external DoF. Defaults to None.
            internal (numpy array, optional): If no result dict is supplied,
                then pass a numpy array of the internal DoF. Defaults to None.
            chi_2 (numpy array, optional): If no result dict is supplied,
                then pass a numpy array of the chi_2 values. Defaults to None.
            run (int, optional): If no result dict is supplied, then pass the
                run number. Defaults to None.
            global_update (bool, optional): If True, update all of the particles
                as a single swarm. Defaults to False.
            verbose (bool, optional): Print out information. Defaults to False.
            n_swarms (int, optional): If global_update is False, it use the
                Swarm.n_swarms parameter. This value can be overwritten if
                desired by supplying it as an argument. This could be useful for
                strategies that enable small subswarms to communicate, e.g.
                initially have 2^n swarms, then after some iterations, change to
                2^(n-1) swarms for 1 or more iterations. This would propagate
                information between swarms without doing a full global update.
                Defaults to None.

        Returns:
            tuple: Tuple of numpy arrays containing the external and internal
                degrees of freedom
        """
        if result is not None:
            external = result["external"]
            internal = result["internal"]
            chi_2 = result["chi_2"]
            run = result["GALLOP Iter"]
        else:
            if external is None and internal is None:
                logger.error("No DoFs supplied!")
                exit()
        # GALLOP_PSO_ASU: the space-group orbit is handled in the velocity
        # update (minimal-image comparison of the references), so the particle
        # state is left exactly as the local optimiser returned it - no jumps,
        # and pbest/velocity stay in the same gauge as the positions.
        self.position = self.get_position_from_dof(external, internal)
        if self.n_particles is None:
            self.n_particles = external.shape[0]

        if n_swarms is not None:
            self.n_swarms = n_swarms

        if self.particle_best_position is None:
            self.particle_best_position = np.copy(self.position)
            self.best_chi_2 = np.copy(chi_2)
        if self.velocity is None:
            self.velocity = np.zeros_like(self.position)
        self.update_best(chi_2)

        if not global_update:
            if self.global_update_freq is not None and self.global_update:
                if (run + 1) % self.global_update_freq == 0 and run != 0:
                    global_update = True
        self.get_new_velocities(global_update=global_update, verbose=verbose)
        self.position = self.position + self.velocity

        if verbose:
            logger.info(
                "%s %s %s %s %s %s",
                self.velocity.min(),
                self.velocity.max(),
                self.velocity.mean(),
                self.velocity.std(),
                np.abs(self.velocity).mean(),
                np.abs(self.velocity).std(),
            )

        external, internal = self.get_new_external_internal(self.position)

        return external, internal

    def get_CIF_of_best(
        self,
        n_reflections: int | None = None,
        one_for_each_subswarm: bool = True,
        filename_root: str | None = None,
        run: int | None = None,
        start_time: float | None = None,
    ) -> Any:
        """
        Get a CIF of the best results found by the particle swarm

        Args:
            n_reflections (int, optional): The number of reflections used in the
                SDPD attempts. May be useful if comparing resolutions, but not
                normally needed. If None, then n_reflections = all reflections.
                Defaults to None.
            one_for_each_subswarm (bool, optional): A separate CIF for every
                independent subswarm rather than just the best globally.
                Defaults to True.
            filename_root (str, optional): Specify the root filename to use.
                If None, then use the structure name as the root.
                Defaults to None.
            run (int, optional): The GALLOP iteration. Defaults to None.
            start_time (float, optional): A float produced by time.time() that
                indicates when the run started. Defaults to None.
        """
        if not one_for_each_subswarm:
            external, internal = self.get_new_external_internal(
                self.particle_best_position
            )
            chi_2 = self.best_chi_2
            external = external[chi_2 == chi_2.min()]
            internal = internal[chi_2 == chi_2.min()]
            if external.shape[0] > 1:
                external = external[0]
                internal = internal[0]
            chi2s = [chi_2.min()]
            external = external.reshape(1, -1)
            internal = internal.reshape(1, -1)
        else:
            positions, chi2s = [], []
            for i in range(self.n_swarms):
                subswarm = self.n_particles // self.n_swarms
                begin = i * subswarm
                end = (i + 1) * subswarm
                swarm_best_pos = self.particle_best_position[begin:end]
                swarm_chi2 = self.best_chi_2[begin:end]
                best_pos = swarm_best_pos[swarm_chi2 == swarm_chi2.min()]
                # If more than one particle has the same chi2, only save one
                # of them.
                if best_pos.shape[0] > 1:
                    best_pos = best_pos[0].reshape(1, -1)
                best_chi_2 = swarm_chi2.min()
                positions.append(best_pos)
                chi2s.append(best_chi_2)
            positions = np.vstack(positions)
            chi2s = np.array(chi2s)
            external, internal = self.get_new_external_internal(positions)
        if filename_root is None:
            filename_root = self.Crystal.name
        for i in range(external.shape[0]):
            result = {}
            result["external"] = external[i]
            result["internal"] = internal[i]
            result["chi_2"] = chi2s[i]
            if run is None:
                result["GALLOP Iter"] = len(self.swarm_progress)
            else:
                result["GALLOP Iter"] = run
            if start_time is None:
                start_time = time.time()
            save_CIF_of_best_result(
                self.Crystal,
                result,
                start_time,
                n_reflections,
                filename_root=filename_root + "_swarm_" + str(i),
            )

    def reset_position_and_velocity(self) -> None:
        """
        Reset the Particle swarm
        """
        self.particle_best_position = None
        self.velocity = None
        self.swarm_progress = []
        self.best_subswarm_chi2 = []
