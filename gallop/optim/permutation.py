# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""Permutation (S_k) invariance for exactly-identical fragments.

Why this exists
---------------
The ASU comparison in ``swarm.py`` exploits the *space-group* orbit of each
fragment placement: the crystal is unchanged by replacing a fragment's
``(t, q)`` with ``(W t + w, W q)``, so a particle sitting on an equivalent image
of the reference should feel no pull. That handles the ``(SG)^k`` factor of the
full invariance group. It does not handle *permutation* of identical copies,
which is the other factor of the wreath product ``S_k : (SG)^k``.

The failure it fixes: with k identical copies a particle has a 1/k! chance of
agreeing with the reference's labelling. When copies are crossed - particle copy
B sitting where the reference's copy A is - the social pull drags both across
each other, and one crystal gets counted as several distinct solutions.

Exactness requirement (the load-bearing detail)
-----------------------------------------------
A block swap is chi-squared invariant **only if the fragments are identical
under the identity atom mapping**: same elements in the same order, same
connectivity, same refinable-torsion set, and the same *internal geometry*.

Two traps this rules out:

1. **"Same molecule" is not enough.** D-sorbitol is Z'=3: three fragments with
   identical element sequences and connectivity, but refined to different shapes
   (bond lengths 1.5357 / 1.5194 / 1.5332 A; internal interatomic distances
   0.13-0.21 A apart). Swapping their blocks changes the crystal, so the
   permutation must NOT be applied. Detection therefore compares internal
   geometry, not topology or counts.
2. **Isomorphism under a non-identity atom relabelling cannot be exploited.**
   The parameterisation fixes each fragment's atom order, so an atom
   correspondence that permutes atoms is not expressible as a map on
   ``(t, q, torsions)``. Hence identity mapping only - no graph isomorphism.

Measured cases: selexipag has two bit-identical copies (D2 difference exactly
0.0) so S_2 applies; D-sorbitol must be rejected; verapamil has no repeated
fragment and must be a strict no-op.

Status
------
Wired into ``Swarm._minimal_image`` behind ``GALLOP_PSO_PERM`` (default **off**,
via ``Swarm._minimal_image_dispatch``). Validated by
``triton_kernels/permutation_check.py``: no-op bit-identical when there are no
identical copies, swap invariance ~2e-15 in both WRAP layouts. Not adopted — it
needs a multi-seed selexipag comparison; selexipag is the only packaged
structure with identical fragments (sorbitol is rejected by detection).
"""

import itertools

import numpy as np

# Weighting of the three incommensurable distance terms. The cost mixes turns
# (translations), a sign-agnostic quaternion chord, and radians (torsions), so
# the relative weighting is a modelling choice, not something derivable.
# Exposed rather than hidden because it is the open question flagged in
# PSO_ASU_notes.md. Equal weighting is arbitrary but unbiased between the two
# representations, and is the thing to revisit if the assignment misbehaves.
W_TRANS = 1.0
W_QUAT = 1.0
W_TORS = 1.0

# Vectorised permutation enumeration is done for k up to this; cost is k! * n
# temporaries. Z' is small in practice (sorbitol 3, selexipag 2). Above this the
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

def _internal_geometry(zobj):
    """Placement-invariant internal geometry: D2 and interatomic distances."""
    d2 = getattr(zobj, "initial_D2_no_H", None)
    if d2 is None or np.asarray(d2).size == 0:
        d2 = getattr(zobj, "initial_D2", None)
    d2 = np.asarray(d2, dtype=np.float64).reshape(-1)
    cart = getattr(zobj, "initial_cartesian_no_H", None)
    if cart is None:
        cart = getattr(zobj, "initial_cartesian", None)
    if cart is None:
        return d2, None
    c = np.asarray(cart, dtype=np.float64).reshape(-1, 3)
    d = c[:, None, :] - c[None, :, :]
    return d2, np.linalg.norm(d, axis=-1)


def _signature(zobj):
    def arr(name):
        return tuple(np.asarray(getattr(zobj, name)).reshape(-1).tolist())
    raw_elements = getattr(zobj, "elements_no_H", None)
    return dict(
        elements=() if raw_elements is None else tuple(raw_elements),
        bond=arr("bond_connection_no_H"),
        angle=arr("angle_connection_no_H"),
        torsion=arr("torsion_connection_no_H"),
        refinable=tuple(sorted(np.asarray(
            getattr(zobj, "torsion_refinable_indices_no_H", []))
            .reshape(-1).tolist())),
    )


def identical(a, b):
    """(verdict, reason) for interchangeability under the identity mapping.

    The reason string exists so a caller or test can see *why* a pair was
    rejected - which matters for sorbitol, where the rejection is subtle.
    """
    sa, sb = _signature(a), _signature(b)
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
    d2a, ia = _internal_geometry(a)
    d2b, ib = _internal_geometry(b)
    if d2a.shape != d2b.shape:
        return False, "D2 shape differs"
    if not np.array_equal(d2a, d2b) and not np.allclose(
            d2a, d2b, atol=IDENTICAL_ATOL, rtol=0.0):
        return False, ("internal geometry differs (max|dD2| = "
                       f"{np.abs(d2a - d2b).max():.3e})")
    if ia is not None and ib is not None and not np.array_equal(ia, ib) \
            and not np.allclose(ia, ib, atol=IDENTICAL_ATOL, rtol=0.0):
        return False, ("internal distances differ (max = "
                       f"{np.abs(ia - ib).max():.3e} A)")
    return True, "exact"


def detect_groups(zmatrices, verbose=False):
    """Groups of fragment indices that are exactly interchangeable (size >= 2).

    Fragments that are the same molecule but not identically refined, such as
    D-sorbitol's Z'=3, are deliberately excluded.
    """
    n = len(zmatrices)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            ok, reason = identical(zmatrices[i], zmatrices[j])
            if verbose:
                tag = "interchangeable" if ok else "NOT interchangeable"
                print(f"    frags {i},{j}: {tag} - {reason}")
            if ok:
                parent[find(i)] = find(j)
    buckets = {}
    for i in range(n):
        buckets.setdefault(find(i), []).append(i)
    out = [sorted(v) for v in buckets.values() if len(v) >= 2]
    if verbose:
        print(f"    identical-copy groups: {out}")
    return out


def groups_for(state, verbose=False):
    """Cached ``detect_groups`` for a Swarm instance's structure."""
    cached = getattr(state, "_perm_groups_cache", None)
    if cached is None:
        cached = detect_groups(state.Structure.zmatrices, verbose=verbose)
        state._perm_groups_cache = cached
    return cached


# ---------------------------------------------------------------------------
# torsion column bookkeeping
# ---------------------------------------------------------------------------

def torsion_slices(zmatrices):
    """Column range of each fragment's refinable torsions in the state vector."""
    out, start = [], 0
    for z in zmatrices:
        k = len(np.asarray(
            getattr(z, "torsion_refinable_indices_no_H", [])).reshape(-1))
        out.append(slice(start, start + k))
        start += k
    return out


def _wrapped_norm(t):
    """Component-wise wrapped L2 norm of fractional translations (..., 3)."""
    return np.linalg.norm(t - np.round(t), axis=-1)


def torsion_columns(zmatrices, st, wrap):
    """Absolute column indices of each fragment's torsion block.

    WRAP=1 stores one column per torsion; WRAP=0 stores ALL sines then ALL
    cosines, so a fragment's block is two disjoint ranges and is NOT a single
    slice. Getting this wrong leaves a swapped torsion block unrepaired.
    """
    sl = torsion_slices(zmatrices)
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


def _torsion_norm(a, b, wrap):
    """Per-row distance between two torsion blocks.

    WRAP=1: wrapped angular distance over radians. WRAP=0: plain L2 in the
    sin/cos embedding, matching how the rest of that representation compares.
    """
    d = a - b
    if wrap:
        d = d - 2.0 * np.pi * np.round(d / (2.0 * np.pi))
    return np.linalg.norm(d, axis=1)


def _torsion_cols(st, wrap):
    n_pos, n_rot = st["n_pos"], st["n_rot"]
    return slice(n_pos + n_rot if wrap else 2 * n_pos + n_rot, None)


def _wrapped_torsion_norm(a, b):
    """Per-row wrapped angular distance between two torsion blocks."""
    d = a - b
    d = d - 2.0 * np.pi * np.round(d / (2.0 * np.pi))
    return np.linalg.norm(d, axis=1)


# ---------------------------------------------------------------------------
# per-particle assignment
# ---------------------------------------------------------------------------

def assign(cost, k):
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
    print(f"[gallop] permutation group of size {k} exceeds the vectorised "
          f"limit ({MAX_VECTORISED_K}); using a per-particle Hungarian loop")
    from scipy.optimize import linear_sum_assignment
    perm = np.empty((n, k), dtype=np.int64)
    tot = np.empty(n)
    for i in range(n):
        r, c = linear_sum_assignment(cost[:, :, i])
        perm[i, r] = c
        tot[i] = cost[r, c, i].sum()
    return perm, tot


def permutation_minimal_image(state, ref_vec, pos_vec, groups=None, stats=None):
    """``Swarm._minimal_image`` extended with the identical-copy assignment.

    Drop-in replacement. It *starts* from the existing space-group result, so
    with no identical copies it returns exactly what ``_minimal_image`` returns -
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
    st = state._asu_setup()
    if not st["ops"]:
        return ref_vec
    ref_vec = np.asarray(ref_vec, dtype=np.float64)
    pos_vec = np.asarray(pos_vec, dtype=np.float64)
    if ref_vec.ndim == 1:
        ref_vec = ref_vec.reshape(1, -1)
    n = pos_vec.shape[0]
    if ref_vec.shape[0] == 1 and n > 1:
        ref_vec = np.repeat(ref_vec, n, axis=0)

    out = state._minimal_image(ref_vec, pos_vec)   # space-group pass first

    gs = groups_for(state) if groups is None else groups
    if not gs:
        return out

    wrap = state._wrap_mode()
    tcols = _torsion_cols(st, wrap)
    tsl = torsion_slices(state.Structure.zmatrices)
    idx = np.arange(n)
    ref_tors_all, pos_tors_all = ref_vec[:, tcols], pos_vec[:, tcols]
    tsl_abs = torsion_columns(state.Structure.zmatrices, st, wrap)
    swapped = np.zeros(n, dtype=bool)

    for g in gs:
        k = len(g)
        # per reference copy: its space-group candidate images (m, n, {3,4})
        cand_t, cand_q, ok = [], [], True
        for fa in g:
            frag_a = st["frags"][fa]
            t_r, q_r = state._placement_from_vec(ref_vec, frag_a, wrap)
            ct, cq = state._fragment_images(t_r, q_r, frag_a, st)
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
            t_p, q_p = state._placement_from_vec(pos_vec, frag_b, wrap)
            pos_t.append(t_p)
            pos_q.append(q_p)

        cost = np.zeros((k, k, n))
        img = np.zeros((k, k, n), dtype=np.int64)
        for ai in range(k):
            ct, cq = cand_t[ai], cand_q[ai]
            for bi in range(k):
                d = W_TRANS * _wrapped_norm(ct - pos_t[bi][None, :, :])
                d = np.asarray(d)
                if d.ndim == 1:
                    d = d.reshape(1, n)
                if cq is not None and pos_q[bi] is not None:
                    cqn = cq / np.maximum(
                        np.linalg.norm(cq, axis=2, keepdims=True), 1e-12)
                    qpn = pos_q[bi] / np.maximum(
                        np.linalg.norm(pos_q[bi], axis=1, keepdims=True), 1e-12)
                    d = d + W_QUAT * (2.0 - 2.0 * np.abs(
                        np.einsum("mnj,nj->mn", cqn, qpn)))
                img[ai, bi] = np.argmin(d, axis=0)
                c = d.min(axis=0)
                ca, cb = tsl_abs[g[ai]], tsl_abs[g[bi]]
                if ca.size and cb.size:
                    c = c + W_TORS * _torsion_norm(
                        ref_vec[:, ca], pos_vec[:, cb], wrap)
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
        for a in range(k):
            inv[idx, perm[:, a]] = a
        CT = np.stack(cand_t, axis=0)                       # (k, m, n, 3)
        CQ = None if cand_q[0] is None else np.stack(cand_q, axis=0)
        for bi, fb in enumerate(g):
            a = inv[:, bi]                       # (n,) reference copy -> copy bi
            sel_img = img[a, bi, idx]            # (n,) its best image index
            sel_t = CT[a, sel_img, idx]
            sel_q = None
            if CQ is not None:
                sel_q = CQ[a, sel_img, idx]
                if pos_q[bi] is not None:
                    sgn = np.where(
                        np.einsum("nj,nj->n", sel_q, pos_q[bi]) < 0.0,
                        -1.0, 1.0)
                    sel_q = sel_q * sgn[:, None]
            state._write_placement(out, st["frags"][fb], sel_t, sel_q, wrap)
            # Torsions travel with the block. _write_placement only handles
            # placement, so without this a swapped torsion block would survive
            # and the repaired reference would not match the particle.
            for a0 in range(k):
                sa, sb = tsl_abs[g[a0]], tsl_abs[g[bi]]
                if sb.size == 0:
                    continue
                m = (a == a0)
                if m.any():
                    out[np.ix_(m, sb)] = ref_vec[np.ix_(m, sa)]
            swapped |= a != bi
    if stats is not None:
        stats.append(dict(n_swapped=int(swapped.sum()), n=n))
    return out
