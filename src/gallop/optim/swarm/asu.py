"""Asymmetric-unit (space-group) canonicalisation of swarm placements.

The structural DoF are per fragment: a fractional translation, a quaternion
and torsions. The crystal is invariant under its space-group operations, so
the placement ``(t, q)`` and ``(W t + w, W o q)`` describe the same crystal
with identical torsions. Only operations whose rotational part is proper
(det +1) qualify for a chirality-locked fragment; improper operations are
allowed only for fragments that can represent their own mirror image.

The minimal-image rule replaces each reference fragment placement by the
representable image closest to the particle, so equivalent crystals do not
pull on each other. Identical-copy (S_k) assignment is delegated to
:mod:`gallop.optim.permutation`.
"""

from __future__ import annotations

from typing import Any, TypedDict, cast

import numpy as np

from gallop.optim.swarm.representation import (
    SwarmConfig,
    SwarmRepresentation,
    wrap_fractional,
    wrapped_norm,
)


class FragmentSpec(TypedDict):
    """Column layout and local frame of one fragment in the swarm vector."""

    pos: np.ndarray
    rot: np.ndarray | None
    s0: np.ndarray | None
    s1: np.ndarray | None
    s2: np.ndarray | None
    n_atoms: int
    ops: list[int]


class AsuSetup(TypedDict):
    """Cached space-group operations and per-fragment placement metadata."""

    ops: list[tuple[np.ndarray, np.ndarray]]
    Linv: np.ndarray
    Lmat: np.ndarray
    frags: list[FragmentSpec]
    n_pos: int
    n_rot: int


def kabsch_residual(A: np.ndarray, B: np.ndarray) -> float:
    """Max residual of the best rigid fit of A onto B (A, B: (n,3))."""
    Ac, Bc = A.mean(0), B.mean(0)
    H = (A - Ac).T @ (B - Bc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.abs((A - Ac) @ R.T + Bc - B).max())


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Return the signed dihedral angle for four Cartesian points."""
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    m = np.cross(n1, b2 / np.maximum(np.linalg.norm(b2), 1e-12))
    return float(np.arctan2(np.dot(m, n2), np.dot(n1, n2)))


def mirror_representable(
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
                    dihedral(
                        cart[int(tor[a])],
                        cart[int(ang[a])],
                        cart[int(bond[a])],
                        cart[a],
                    )
                )
            )
            if min(abs(d), abs(d - np.pi)) > 1e-3:
                return False
    return kabsch_residual(cart * np.array([1.0, 1.0, -1.0]), cart) < 1e-3


def rotation_matrices(q: np.ndarray) -> np.ndarray:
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


def quaternions_from_rotation_matrices(R: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rotation_matrices` (robust to all traces)."""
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
    return cast(np.ndarray, out / np.maximum(nrm, 1e-12))


def frames_from_points(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Orthonormal basis (N,3,3) with columns built from three point sets."""
    e1 = p1 - p0
    e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = p2 - p0
    e2 = e2 - (e2 * e1).sum(axis=1, keepdims=True) * e1
    e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-12)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=2)


class AsuPlacement:
    """Space-group placement canonicalisation and minimal-image comparisons."""

    def __init__(
        self,
        crystal: Any,
        representation: SwarmRepresentation,
        config: SwarmConfig,
    ) -> None:
        """Bind structure, representation and swarm configuration."""
        self._crystal = crystal
        self._representation = representation
        self.config = config
        self._setup_cache: AsuSetup | None = None

    def setup(self) -> AsuSetup:
        """Cached space-group data for placement canonicalisation.

        ops      - [(W (3,3), w (3,))] for the operations with proper rotation
                   part (improper ones would mirror the fragment shape, which
                   the parametrisation cannot represent)
        Linv     - lattice inverse (fractional = cartesian @ Linv)
        frags    - per fragment: (position cols, rotation cols or None, local
                   frame atoms s0, s1, s2 or None)
        """
        if self._setup_cache is not None:
            return self._setup_cache
        S = self._crystal
        suffix = "_no_H" if bool(getattr(S, "ignore_H_atoms", True)) else ""
        aff = np.asarray(S.affine_matrices, dtype=np.float64).reshape(-1, 4, 4)
        ops = [
            (aff[k, :3, :3].copy(), aff[k, :3, 3].copy()) for k in range(aff.shape[0])
        ]
        proper = [k for k in range(aff.shape[0]) if np.linalg.det(aff[k, :3, :3]) > 0]
        Linv = np.asarray(S.lattice.inv_matrix, dtype=np.float64)
        n_pos_tot = S.total_position_degrees_of_freedom
        n_rot_tot = S.total_rotation_degrees_of_freedom
        frags: list[FragmentSpec] = []
        # The rotation block starts after ONE translation block in angle space,
        # but after TWO (all sines, then all cosines) in the sin/cos layout.
        rot_col = n_pos_tot if self._representation.is_angles else 2 * n_pos_tot
        for i, zobj in enumerate(S.zmatrices):
            pos_cols = np.arange(3 * i, 3 * i + 3)
            if getattr(zobj, "degrees_of_freedom", 0) >= 7 and n_rot_tot:
                rot_cols: np.ndarray | None = np.arange(rot_col, rot_col + 4)
                rot_col += 4
            else:
                rot_cols = None
            cart = getattr(zobj, f"initial_cartesian{suffix}", None)
            if cart is None:
                cart = getattr(zobj, "initial_cartesian", None)
            cart = None if cart is None else np.asarray(cart).reshape(-1, 3)
            s0: np.ndarray | None = None
            s1: np.ndarray | None = None
            s2: np.ndarray | None = None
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
                    np.asarray(
                        getattr(zobj, f"torsion_refinable_indices{suffix}", [[]])
                    )
                    .reshape(-1)
                    .tolist()
                )
                bond = np.asarray(getattr(zobj, f"bond_connection{suffix}", []))
                ang = np.asarray(getattr(zobj, f"angle_connection{suffix}", []))
                tor = np.asarray(getattr(zobj, f"torsion_connection{suffix}", []))
                achiral = (
                    bool(mirror_representable(cart, bond, ang, tor, ref))
                    if len(bond)
                    else True
                )
                allowed = list(proper) + (
                    [k for k in range(aff.shape[0]) if k not in proper]
                    if achiral
                    else []
                )
            frags.append(
                FragmentSpec(
                    pos=pos_cols,
                    rot=rot_cols,
                    s0=s0,
                    s1=s1,
                    s2=s2,
                    n_atoms=0 if cart is None else cart.shape[0],
                    ops=allowed,
                )
            )
        self._setup_cache = AsuSetup(
            ops=ops,
            Linv=Linv,
            Lmat=np.linalg.inv(Linv),
            frags=frags,
            n_pos=n_pos_tot,
            n_rot=n_rot_tot,
        )
        return self._setup_cache

    def placement_from_vec(
        self, vec: np.ndarray, frag: FragmentSpec, wrap: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """(turns, quaternion) of one fragment from a swarm position vector."""
        pos, rot = frag["pos"], frag["rot"]
        if wrap:
            t = np.asarray(vec)[:, pos] % 1.0
            q = None if rot is None else np.asarray(vec)[:, rot]
        else:
            # The sin/cos layout stores ALL sines and then ALL cosines, so the
            # cosine partner of fragment i is at total_position + pos - not at
            # len(pos) + pos (which would pair other fragments' columns).
            n_pos_tot = int(self._crystal.total_position_degrees_of_freedom)
            t = (
                np.arctan2(np.asarray(vec)[:, pos], np.asarray(vec)[:, n_pos_tot + pos])
                / (2 * np.pi)
            ) % 1.0
            q = None if rot is None else np.asarray(vec)[:, rot]
        return t, q

    def write_placement(
        self,
        vec: np.ndarray,
        frag: FragmentSpec,
        t: np.ndarray,
        q: np.ndarray | None,
        wrap: bool,
    ) -> None:
        """Write (turns, quaternion) back into a swarm position vector."""
        pos, rot = frag["pos"], frag["rot"]
        if wrap:
            vec[:, pos] = t % 1.0
        else:
            n_pos_tot = int(self._crystal.total_position_degrees_of_freedom)
            ang = 2 * np.pi * (t % 1.0)
            vec[:, pos] = np.sin(ang)
            vec[:, n_pos_tot + pos] = np.cos(ang)
        if rot is not None and q is not None:
            vec[:, rot] = q

    def fragment_images(
        self,
        t: np.ndarray,
        q: np.ndarray | None,
        frag: FragmentSpec,
        st: AsuSetup,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """All representable images of a fragment placement.

        t: (n,3) fractional turns; q: (n,4) or None. Returns (cand_t (m,n,3),
        cand_q (m,n,4) or None) - one entry per allowed space-group operation.
        """
        s0, s1, s2 = frag["s0"], frag["s1"], frag["s2"]
        if s0 is None or (q is not None and (s1 is None or s2 is None)):
            return None, None
        Linv, Lmat = st["Linv"], st["Lmat"]
        ops = [st["ops"][k] for k in frag["ops"]]
        if not ops:
            return None, None
        n = t.shape[0]
        cand_t: list[np.ndarray] = []
        cand_q: list[np.ndarray | None] = []
        for W, w in ops:
            if q is None:
                off = s0 @ Linv
                cand_t.append(wrap_fractional(((off + t) @ W.T + w) - off))
                cand_q.append(None)
                continue
            if s1 is None or s2 is None:
                return None, None
            qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            Rp = rotation_matrices(qn)
            s_ = (s0, s1, s2)
            f = np.stack([(sj @ Rp) @ Linv + t for sj in s_], axis=1)
            cw = (f @ W.T + w) @ Lmat
            Bs = frames_from_points(*[np.broadcast_to(sj, (n, 3)) for sj in s_])
            Bc = frames_from_points(cw[:, 0], cw[:, 1], cw[:, 2])
            Rp_new = np.swapaxes(Bc @ np.swapaxes(Bs, 1, 2), 1, 2)
            p = cw[:, 0] - np.einsum(
                "nj,njk->nk", np.broadcast_to(s_[0], (n, 3)), Rp_new
            )
            cand_t.append(wrap_fractional(p @ Linv))
            cand_q.append(quaternions_from_rotation_matrices(Rp_new))
        cand_q_arr: np.ndarray | None
        if cand_q[0] is None:
            cand_q_arr = None
        else:
            cand_q_arr = np.stack([cq for cq in cand_q if cq is not None], axis=0)
        return np.stack(cand_t, axis=0), cand_q_arr

    def minimal_image(
        self, ref_vec: np.ndarray, pos_vec: np.ndarray, st: AsuSetup | None = None
    ) -> np.ndarray:
        """Reference vector with each fragment replaced by the representable
        image closest to pos_vec (per particle).

        This is the minimal-image rule: nothing is moved, the comparison is
        taken in the orbit of the reference, so a particle that already sits on
        an equivalent image of the reference feels (almost) no pull.
        """
        st = self.setup() if st is None else st
        if not st["ops"]:
            return ref_vec
        wrap = self._representation.is_angles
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
            if len(frag["ops"]) < 2:
                continue  # trivial orbit (e.g. P-1 molecule)
            t_p, q_p = self.placement_from_vec(pos_vec, frag, wrap)
            t_r, q_r = self.placement_from_vec(ref_vec, frag, wrap)
            ct, cq = self.fragment_images(t_r, q_r, frag, st)
            if ct is None:
                continue
            d = wrapped_norm(ct - t_p[None, :, :])
            if cq is not None and q_p is not None:
                qpn = q_p / np.maximum(
                    np.linalg.norm(q_p, axis=1, keepdims=True), 1e-12
                )
                cqn = cq / np.maximum(np.linalg.norm(cq, axis=2, keepdims=True), 1e-12)
                dot = np.einsum("mnj,nj->mn", cqn, qpn)
                d = d + (2.0 - 2.0 * np.abs(dot))  # chord, sign-agnostic
            best = np.argmin(d, axis=0)
            idx = np.arange(n)
            # q and -q are the same rotation: write the reference in the
            # PARTICLE's own cover.
            cq_sel = None if cq is None else cq[best, idx].copy()
            if cq_sel is not None and q_p is not None:
                sgn = np.where(np.einsum("nj,nj->n", cq_sel, q_p) < 0.0, -1.0, 1.0)
                cq_sel *= sgn[:, None]
            self.write_placement(out, frag, ct[best, idx], cq_sel, wrap)
        return out
