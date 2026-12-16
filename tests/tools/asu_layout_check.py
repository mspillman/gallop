"""Regression check for the ASU placement helpers against the swarm layout.

The swarm position vector has two layouts:

  GALLOP_PSO_WRAP=1 (angle space):
      [ t_0(3) t_1(3) ... | q_0(4) q_1(4) ... | torsions ]
  GALLOP_PSO_WRAP=0 (the original sin/cos layout):
      [ sin(t_0) ... sin(t_{m-1}) | cos(t_0) ... cos(t_{m-1}) | q_0 q_1 ... | sin(tors) cos(tors) ]

Two consequences the ASU helpers originally got wrong, both only visible with
more than one fragment (with one fragment the wrong offsets coincide with the
truth):

  * the cosine block is offset by the TOTAL translation count, not the
    per-fragment count (3);
  * the rotation block starts at 2*total_position in the sin/cos layout, not at
    total_position.

Together they paired each fragment with another fragment's columns, so the
minimal-image comparison ran on scrambled references. Checks below pin both,
plus the minimal-image invariance (C1) and the torsion pass-through:

  A  decode: translations and quaternions recovered from the position vector
     must equal the external degrees of freedom they were encoded from;
  B  write round trip: writing a placement back must reproduce the vector;
  C  C1: for a reference built as a genuine non-identity symmetry image of the
     particle, the minimal image must land on the particle (~1e-12), while the
     raw reference is far away;
  D  torsions of the reference must pass through the minimal image unchanged.

Run:  .venv/bin/python tests/tools/asu_layout_check.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "gallop", "example_data")

STRUCTURES = [
    # one fragment: the case where the wrong offsets coincide with the truth
    ("Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
    # two fragments, one a single atom (no rotation columns)
    ("Verapamil", "Verap.sdi", ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]),
    # two fragments with the same DoF layout - the case that broke
    ("Selexipag", "Selexipag/Selexipag.sdi",
     ["Selexipag/selexipag_1.zmatrix", "Selexipag/selexipag_2.zmatrix"]),
    # three fragments
    ("Sorbitol", "100_d-sorbitol/GLUCIT03_refit.sdi",
     [f"100_d-sorbitol/GLUCIT03_{i}.zmatrix" for i in (1, 2, 3)]),
]

TOL = 1e-9


def build(name, sdi, zms, n_particles=8):
    from gallop.structure import Structure
    from gallop.optim import Swarm, seed_everything

    seed_everything(1234)
    s = Structure(name=name, ignore_H_atoms=True)
    s.add_data(f"{DATA}/{sdi}", source="DASH")
    for z in zms:
        s.add_zmatrix(f"{DATA}/{z}")
    s.get_total_degrees_of_freedom(verbose=False)
    sw = Swarm(s, n_particles=n_particles, n_swarms=1)
    ext, internal = sw.get_initial_positions()
    return sw, np.asarray(ext, float), np.asarray(internal, float)


def unit(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def quat_gap(a, b):
    """Angular disagreement of two quaternion columns, up to the double cover."""
    d = np.abs(np.einsum("nj,nj->n", unit(a), unit(b)))
    return float(np.abs(d - 1.0).max())


def check(wrap, name, sdi, zms, results):
    from gallop.optim import swarm as swm

    sw, ext, internal = build(name, sdi, zms)
    S = sw.Structure
    n_pos = S.total_position_degrees_of_freedom
    n_rot = S.total_rotation_degrees_of_freedom
    # rotation block start in the POSITION vector, per layout
    off_q = n_pos if wrap else 2 * n_pos
    pos = sw.get_position_from_dof(ext, internal)
    st = sw._asu_setup()
    n_place = off_q + n_rot              # placement columns = translations + rotations
    torsions = slice(n_place, None)

    failures = []
    # ---- A: decode against the external dof it was encoded from
    kq = 0
    for fi, frag in enumerate(st["frags"]):
        t, q = sw._placement_from_vec(pos, frag, wrap)
        err_t = float(np.abs(t - ext[:, 3*fi:3*fi+3] % 1.0).max())
        if frag["rot"] is not None:
            err_q = quat_gap(q, ext[:, n_pos+4*kq:n_pos+4*kq+4])
            kq += 1
        else:
            err_q = 0.0
        if max(err_t, err_q) > TOL:
            failures.append(f"A frag{fi} decode t {err_t:.2e} q {err_q:.2e}")
        # ---- B: write round trip on this fragment's own columns
        out = np.array(pos, copy=True)
        sw._write_placement(out, frag, t, q, wrap)
        cols = list(frag["pos"]) + ([] if frag["rot"] is None
                                    else list(frag["rot"]))
        if not wrap:
            cols += [n_pos + c for c in frag["pos"]]
        err_w = float(np.abs(out[:, cols] - pos[:, cols]).max())
        if err_w > TOL:
            failures.append(f"B frag{fi} round-trip {err_w:.2e}")

    # ---- C/D: minimal image of a genuine non-identity image of the particle
    ref = np.array(pos, copy=True)
    moved = 0
    for frag in st["frags"]:
        t, q = sw._placement_from_vec(pos, frag, wrap)
        ct, cq = sw._fragment_images(t, q, frag, st)
        if ct is None:
            continue
        d = swm._wrapped_norm(ct - t[None, :, :])
        if cq is not None and q is not None:
            d = d + (2.0 - 2.0 * np.abs(np.einsum("mnj,nj->mn", unit(cq), unit(q))))
        k = int(np.argmax(d.mean(axis=1)))          # farthest available image
        if d[k].mean() < 1e-6:
            continue                                # only the identity is available
        sw._write_placement(ref, frag, ct[k], None if cq is None else cq[k], wrap)
        moved += 1
    if moved:
        # give the reference different torsions: they must pass through untouched
        ref[:, torsions] = 0.75 * pos[:, torsions]
        mi = sw._minimal_image(ref, pos)

        def sign_aware(a, b):
            a, b = np.array(a, float), np.array(b, float)
            if n_rot:
                flip = (a[:, off_q:n_place] * b[:, off_q:n_place]).sum(axis=1) < 0
                a = a.copy()
                a[flip, off_q:n_place] *= -1.0
            return float(np.abs(a - b).max())

        d_raw = sign_aware(ref, pos)
        d_mi = sign_aware(mi[:, :n_place], pos[:, :n_place])
        err_tor = float(np.abs(mi[:, torsions] - ref[:, torsions]).max())
        if d_raw < 0.5:
            failures.append(f"C reference image too close ({d_raw:.2e}) - test vacuous")
        if d_mi > TOL:
            failures.append(f"C minimal image residual {d_mi:.2e} (want ~0)")
        if err_tor > TOL:
            failures.append(f"D torsion pass-through {err_tor:.2e}")
        results.append((wrap, name, d_raw, d_mi, err_tor, failures))
    else:
        results.append((wrap, name, float("nan"), float("nan"), 0.0, failures))


def main():
    results = []
    old = os.environ.get("GALLOP_PSO_ASU")
    os.environ["GALLOP_PSO_ASU"] = "1"
    try:
        for wrap in (1, 0):
            os.environ["GALLOP_PSO_WRAP"] = "1" if wrap else "0"
            print(f"\n=== GALLOP_PSO_WRAP={wrap} "
                  f"({'angle space' if wrap else 'sin/cos layout'}) ===")
            for name, sdi, zms in STRUCTURES:
                check(wrap, name, sdi, zms, results)
    finally:
        if old is None:
            os.environ.pop("GALLOP_PSO_ASU", None)
        else:
            os.environ["GALLOP_PSO_ASU"] = old

    n_fail = 0
    for wrap, name, d_raw, d_mi, err_tor, failures in results:
        n_fail += len(failures)
        status = "ok" if not failures else "FAIL"
        print(f"  WRAP={wrap} {name:12s} raw-ref {d_raw:8.3f} "
              f"minimal-image {d_mi:9.2e} torsion-pass {err_tor:.2e}  {status}")
        for f in failures:
            print(f"        {f}")
    print()
    if n_fail:
        print(f"RESULT: FAIL - {n_fail} check(s) failed")
        return 1
    print("RESULT: PASS - ASU placement helpers match the swarm layout in both modes")
    return 0


if __name__ == "__main__":
    sys.exit(main())