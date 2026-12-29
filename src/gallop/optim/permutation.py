"""Permutation (S_k) invariance for exactly-identical fragments.

The space-group minimal-image comparison accounts for replacing each fragment
placement by an equivalent symmetry image, which handles the (SG)^k part of the
invariance group. It does not handle swapping identical copies, which is the
other factor S_k. With k identical copies a particle can label the copies
differently from the reference; the social pull then drags crossed copies past
each other and one crystal can be mistaken for several distinct solutions.

A block swap is chi-squared invariant only if the fragments are identical under
the identity atom mapping: the same elements in the same order, the same
connectivity, the same refinable-torsion set and the same internal geometry.
"Molecule" or topology alone is not enough: copies with identical connectivity
but different refined geometry cannot be swapped. Atom relabelling is also not
exploited, because the parameterisation fixes each fragment's atom order and an
atom correspondence that permutes atoms cannot be represented as a map on
(t, q, torsions). Detection therefore compares exact internal geometry under the
identity mapping.

Wired into the ASU minimal-image dispatch behind the pso_perm setting (default
off, via Swarm._canonicalise_reference -> AsuPlacement). Tests in
tests/optim/test_permutation.py cover detection, no-op bit-identity and swap
invariance in both swarm vector layouts.
"""

import itertools
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from gallop.core.fragments import Fragment
    from gallop.optim.swarm import Swarm

from gallop.optim.swarm.representation import wrapped_norm

logger = logging.getLogger(__name__)

# Weighting of the three incommensurable distance terms. The cost mixes turns
# (translations), a sign-agnostic quaternion chord, and radians (torsions), so
# the relative weighting is a modelling choice, not something derivable.
# Exposed rather than hidden because equal weighting is a modelling choice
# between the two representations, to revisit if the assignment misbehaves.
W_TRANS = 1.0
W_QUAT = 1.0
W_TORS = 1.0

# Vectorised permutation enumeration is done for k up to this; cost is k! * n
# temporaries. Z' is small in practice (typically 2-3). Above this the
# assignment falls back to a per-particle Hungarian loop, which is correct but
# slow, and is reported so a surprising k cannot pass silently.
MAX_VECTORISED_K = 4

# Exactness tolerance for the internal-geometry comparison, deliberately far
# below any chi-squared sensitivity: a wrong "identical" verdict silently
# corrupts the objective, whereas a missed one only forfeits performance.
IDENTICAL_ATOL = 1e-9


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------


def _internal_geometry(
    zobj: "Fragment", *, ignore_hydrogens: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """Placement-invariant internal geometry: D2 and interatomic distances."""
    suffix = "_no_H" if ignore_hydrogens else ""
    d2 = getattr(zobj, f"initial_D2{suffix}", None)
    if d2 is None or np.asarray(d2).size == 0:
        d2 = getattr(zobj, "initial_D2", None)
    d2 = np.asarray(d2, dtype=np.float64).reshape(-1)
    cart = getattr(zobj, f"initial_cartesian{suffix}", None)
    if cart is None:
        cart = getattr(zobj, "initial_cartesian", None)
    if cart is None:
        return d2, None
    c = np.asarray(cart, dtype=np.float64).reshape(-1, 3)
    d = c[:, None, :] - c[None, :, :]
    return d2, np.linalg.norm(d, axis=-1)


def _signature(
    zobj: "Fragment", *, ignore_hydrogens: bool = True
) -> dict[str, tuple[Any, ...]]:
    """Return the element, connectivity and refinable-torsion signature of a fragment."""
    suffix = "_no_H" if ignore_hydrogens else ""

    def arr(name: str) -> tuple[Any, ...]:
        """Return a flattened tuple view of a fragment connectivity attribute."""
        return tuple(np.asarray(getattr(zobj, name)).reshape(-1).tolist())

    raw_elements = getattr(zobj, f"elements{suffix}", None)
    return dict(
        elements=() if raw_elements is None else tuple(raw_elements),
        bond=arr(f"bond_connection{suffix}"),
        angle=arr(f"angle_connection{suffix}"),
        torsion=arr(f"torsion_connection{suffix}"),
        refinable=tuple(
            sorted(
                np.asarray(getattr(zobj, f"torsion_refinable_indices{suffix}", []))
                .reshape(-1)
                .tolist()
            )
        ),
    )


def identical(
    a: "Fragment", b: "Fragment", *, ignore_hydrogens: bool = True
) -> tuple[bool, str]:
    """(verdict, reason) for interchangeability under the identity mapping.

    The reason string lets a caller or test see why a pair was rejected,
    including same-connectivity copies whose refined internal geometry differs.
    """
    sa, sb = (
        _signature(a, ignore_hydrogens=ignore_hydrogens),
        _signature(b, ignore_hydrogens=ignore_hydrogens),
    )
    if not sa["elements"] or not sb["elements"]:
        return False, "missing element list"
    if len(sa["elements"]) != len(sb["elements"]):
        return False, "atom count differs"
    if sa["elements"] != sb["elements"]:
        return False, "element sequence differs"
    for k in ("bond", "angle", "torsion"):
        if sa[k] != sb[k]:
            return False, f"{k} connectivity differs"
    if sa["refinable"] != sb["refinable"]:
        return False, "refinable torsion set differs"
    d2a, ia = _internal_geometry(a, ignore_hydrogens=ignore_hydrogens)
    d2b, ib = _internal_geometry(b, ignore_hydrogens=ignore_hydrogens)
    if d2a.shape != d2b.shape:
        return False, "D2 shape differs"
    if not np.array_equal(d2a, d2b) and not np.allclose(
        d2a, d2b, atol=IDENTICAL_ATOL, rtol=0.0
    ):
        return False, (
            f"internal geometry differs (max|dD2| = {np.abs(d2a - d2b).max():.3e})"
        )
    if (
        ia is not None
        and ib is not None
        and not np.array_equal(ia, ib)
        and not np.allclose(ia, ib, atol=IDENTICAL_ATOL, rtol=0.0)
    ):
        return False, (
            f"internal distances differ (max = {np.abs(ia - ib).max():.3e} A)"
        )
    return True, "exact"


def detect_groups(
    zmatrices: list["Fragment"],
    verbose: bool = False,
    *,
    ignore_hydrogens: bool = True,
) -> list[list[int]]:
    """Groups of fragment indices that are exactly interchangeable (size >= 2).

    Fragments with the same molecule and connectivity but different refined
    internal geometry are deliberately excluded.
    """
    n = len(zmatrices)
    parent = list(range(n))

    def find(i: int) -> int:
        """Find the union-find representative for index i."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            ok, reason = identical(
                zmatrices[i], zmatrices[j], ignore_hydrogens=ignore_hydrogens
            )
            if verbose:
                tag = "interchangeable" if ok else "NOT interchangeable"
                logger.info("    frags %s,%s: %s - %s", i, j, tag, reason)
            if ok:
                parent[find(i)] = find(j)
    buckets: dict[int, list[int]] = {}
    for i in range(n):
        buckets.setdefault(find(i), []).append(i)
    out = [sorted(v) for v in buckets.values() if len(v) >= 2]
    if verbose:
        logger.info("    identical-copy groups: %s", out)
    return out


def groups_for(state: "Swarm", verbose: bool = False) -> list[list[int]]:
    """Cached ``detect_groups`` for a Swarm instance's structure."""
    cached = state.permutation_groups
    if cached is None:
        cached = detect_groups(
            state.crystal.zmatrices,
            verbose=verbose,
            ignore_hydrogens=bool(getattr(state.crystal, "ignore_H_atoms", True)),
        )
        state.permutation_groups = cached
    return cached


# ---------------------------------------------------------------------------
# torsion column bookkeeping
# ---------------------------------------------------------------------------


def torsion_slices(
    zmatrices: list["Fragment"], *, ignore_hydrogens: bool = True
) -> list[slice]:
    """Column range of each fragment's refinable torsions in the state vector."""
    suffix = "_no_H" if ignore_hydrogens else ""
    out, start = [], 0
    for z in zmatrices:
        k = len(
            np.asarray(getattr(z, f"torsion_refinable_indices{suffix}", [])).reshape(-1)
        )
        out.append(slice(start, start + k))
        start += k
    return out


def torsion_columns(
    zmatrices: list["Fragment"],
    st: Mapping[str, Any],
    wrap: bool,
    *,
    ignore_hydrogens: bool = True,
) -> list[np.ndarray]:
    """Absolute column indices of each fragment's torsion block.

    WRAP=1 stores one column per torsion; WRAP=0 stores ALL sines then ALL
    cosines, so a fragment's block is two disjoint ranges and is NOT a single
    slice. Getting this wrong leaves a swapped torsion block unrepaired.
    """
    sl = torsion_slices(zmatrices, ignore_hydrogens=ignore_hydrogens)
    n_tors = sl[-1].stop if sl else 0
    n_pos, n_rot = st["n_pos"], st["n_rot"]
    start = (n_pos + n_rot) if wrap else (2 * n_pos + n_rot)
    out = []
    for r in sl:
        a = np.arange(start + r.start, start + r.stop)
        if wrap:
            out.append(a)
        else:
            b = np.arange(start + n_tors + r.start, start + n_tors + r.stop)
            out.append(np.concatenate([a, b]))
    return out


def _torsion_norm(a: np.ndarray, b: np.ndarray, wrap: bool) -> np.ndarray:
    """Per-row distance between two torsion blocks.

    WRAP=1: wrapped angular distance over radians. WRAP=0: plain L2 in the
    sin/cos embedding, matching how the rest of that representation compares.
    """
    d = a - b
    if wrap:
        d = d - 2.0 * np.pi * np.round(d / (2.0 * np.pi))
    return cast(np.ndarray, np.linalg.norm(d, axis=1))


# ---------------------------------------------------------------------------
# per-particle assignment
# ---------------------------------------------------------------------------


def assign(cost: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-particle optimal assignment from ``cost`` of shape (k, k, n).

    Returns ``perm`` of shape (n, k) with ``perm[n, a] = b``. Exhaustive
    enumeration over k! permutations, vectorised across particles, so it is
    exact rather than a heuristic. Above MAX_VECTORISED_K it falls back to a
    per-particle Hungarian loop (correct, slower, and warned about).
    """
    n = cost.shape[2]
    if k <= MAX_VECTORISED_K:
        perms = list(itertools.permutations(range(k)))
        sums = np.empty((len(perms), n))
        for pi, p in enumerate(perms):
            sums[pi] = sum(cost[a, p[a]] for a in range(k))
        best = np.argmin(sums, axis=0)
        return np.array(perms, dtype=np.int64)[best], sums[best, np.arange(n)]
    logger.warning(
        "permutation group of size %s exceeds the vectorised limit (%s); "
        "using a per-particle Hungarian loop",
        k,
        MAX_VECTORISED_K,
    )
    from scipy.optimize import linear_sum_assignment

    perm = np.empty((n, k), dtype=np.int64)
    tot = np.empty(n)
    for i in range(n):
        r, c = linear_sum_assignment(cost[:, :, i])
        perm[i, r] = c
        tot[i] = cost[r, c, i].sum()
    return perm, tot


def permutation_minimal_image(
    state: "Swarm",
    ref_vec: np.ndarray,
    pos_vec: np.ndarray,
    groups: list[list[int]] | None = None,
    stats: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Space-group minimal image extended with identical-copy permutation assignment.

    It starts from the space-group minimal-image result, so with no identical
    copies it returns exactly what ``AsuPlacement.minimal_image`` returns -
    that bit-identity is the no-op oracle.

    The cost of pairing reference copy a with particle copy b is the distance
    between their placements minimised over that fragment's space-group images,
    plus the wrapped torsion-block distance (which is image-independent).
    Everything is per particle: each particle chooses its own assignment, so the
    cost is (k, k, n) and the enumeration is vectorised across n.

    Images are scored per *pair* and written once for the pair the assignment
    selected; choosing the image per reference copy first and matching afterwards
    would score pairs against the wrong image.
    """
    st = state.asu.setup()
    if not st["ops"]:
        return ref_vec
    ref_vec = np.asarray(ref_vec, dtype=np.float64)
    pos_vec = np.asarray(pos_vec, dtype=np.float64)
    if ref_vec.ndim == 1:
        ref_vec = ref_vec.reshape(1, -1)
    n = pos_vec.shape[0]
    if ref_vec.shape[0] == 1 and n > 1:
        ref_vec = np.repeat(ref_vec, n, axis=0)

    out = state.asu.minimal_image(ref_vec, pos_vec)  # space-group pass first

    gs = groups_for(state) if groups is None else groups
    if not gs:
        return out

    wrap = state.representation.is_angles
    idx = np.arange(n)
    tsl_abs = torsion_columns(
        state.crystal.zmatrices,
        st,
        wrap,
        ignore_hydrogens=bool(getattr(state.crystal, "ignore_H_atoms", True)),
    )
    swapped = np.zeros(n, dtype=bool)

    for g in gs:
        k = len(g)
        # per reference copy: its space-group candidate images (m, n, {3,4})
        cand_t: list[np.ndarray] = []
        cand_q: list[np.ndarray | None] = []
        ok = True
        for fa in g:
            frag_a = st["frags"][fa]
            t_r, q_r = state.asu.placement_from_vec(ref_vec, frag_a, wrap)
            ct, cq = state.asu.fragment_images(t_r, q_r, frag_a, st)
            if ct is None:
                ok = False
                break
            cand_t.append(ct)
            cand_q.append(cq)
        if not ok:
            continue
        # per particle copy: its placement
        pos_t, pos_q = [], []
        for fb in g:
            frag_b = st["frags"][fb]
            t_p, q_p = state.asu.placement_from_vec(pos_vec, frag_b, wrap)
            pos_t.append(t_p)
            pos_q.append(q_p)

        cost = np.zeros((k, k, n))
        img = np.zeros((k, k, n), dtype=np.int64)
        for ai in range(k):
            ct, cq = cand_t[ai], cand_q[ai]
            for bi in range(k):
                d = W_TRANS * wrapped_norm(ct - pos_t[bi][None, :, :])
                d = np.asarray(d)
                if d.ndim == 1:
                    d = d.reshape(1, n)
                q_pb = pos_q[bi]
                if cq is not None and q_pb is not None:
                    cqn = cq / np.maximum(
                        np.linalg.norm(cq, axis=2, keepdims=True), 1e-12
                    )
                    qpn = q_pb / np.maximum(
                        np.linalg.norm(q_pb, axis=1, keepdims=True), 1e-12
                    )
                    d = d + W_QUAT * (
                        2.0 - 2.0 * np.abs(np.einsum("mnj,nj->mn", cqn, qpn))
                    )
                img[ai, bi] = np.argmin(d, axis=0)
                c = d.min(axis=0)
                ca, cb = tsl_abs[g[ai]], tsl_abs[g[bi]]
                if ca.size and cb.size:
                    c = c + W_TORS * _torsion_norm(ref_vec[:, ca], pos_vec[:, cb], wrap)
                cost[ai, bi] = c

        perm, tot = assign(cost, k)
        if stats is not None:
            stats.append(dict(group=list(g), cost=tot))

        # Reconstruct the PARTICLE. `out` must end up with out[fragment g[bi]]
        # close to particle copy bi, so fragment bi receives the image of
        # whichever reference copy was matched to it - the INVERSE permutation.
        # (Writing reference copy a's image into fragment g[a] is the forward
        # map and leaves a cross-copy swap unrepaired.)
        inv = np.empty_like(perm)
        for ref_i in range(k):
            inv[idx, perm[:, ref_i]] = ref_i
        CT = np.stack(cand_t, axis=0)  # (k, m, n, 3)
        if cand_q[0] is None:
            CQ: np.ndarray | None = None
        else:
            CQ = np.stack([q for q in cand_q if q is not None], axis=0)  # (k, m, n, 4)
        for bi, fb in enumerate(g):
            ref_for_copy = inv[:, bi]  # (n,) reference copy -> copy bi
            sel_img = img[ref_for_copy, bi, idx]  # (n,) its best image index
            sel_t = CT[ref_for_copy, sel_img, idx]
            sel_q: np.ndarray | None = None
            if CQ is not None:
                sel_q = CQ[ref_for_copy, sel_img, idx]
                q_pb = pos_q[bi]
                if q_pb is not None:
                    sgn = np.where(np.einsum("nj,nj->n", sel_q, q_pb) < 0.0, -1.0, 1.0)
                    sel_q = sel_q * sgn[:, None]
            state.asu.write_placement(out, st["frags"][fb], sel_t, sel_q, wrap)
            # Torsions travel with the block. _write_placement only handles
            # placement, so without this a swapped torsion block would survive
            # and the repaired reference would not match the particle.
            for ref_i in range(k):
                sa, sb = tsl_abs[g[ref_i]], tsl_abs[g[bi]]
                if sb.size == 0:
                    continue
                row_indices = np.flatnonzero(ref_for_copy == ref_i)
                if row_indices.size:
                    out[np.ix_(row_indices, sb)] = ref_vec[np.ix_(row_indices, sa)]
            swapped |= ref_for_copy != bi
    if stats is not None:
        stats.append(dict(n_swapped=int(swapped.sum()), n=n))
    return out
