"""Permutation (S_k) invariance check. CPU only - does not touch the GPU.

    .venv/bin/python tests/tools/permutation_check.py

Checks, in order of importance:

  1. DETECTION. Selexipag's two fragments must be accepted (bit-identical
     geometry); D-sorbitol's three must be REJECTED (same molecule and
     connectivity, but refined to different shapes - internal distances
     0.13-0.21 A apart); verapamil/famotidine have no repeated fragment. A false
     accept silently corrupts the objective, so this is the gate that matters.
  2. NO-OP. With no identical copies, permutation_minimal_image must equal
     Swarm._minimal_image bit-for-bit.
  3. SWAP INVARIANCE (the correctness oracle). For an exactly-identical group,
     swapping two copies' whole blocks - placement AND torsions - leaves the
     point set unchanged, so the repaired reference must return to the original
     to ~machine precision. This is the property that makes the permutation
     legitimate; it must fail for D-sorbitol, which is why 1 exists.
  4. BOTH LAYOUTS (WRAP=1 angle space, WRAP=0 sin/cos), as asu_layout_check.py.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop.optim import swarm as S
from gallop.optim import permutation as P

DATA = "gallop/example_data"
CASES = {
    "Verapamil": ("Verapamil", f"{DATA}/Verap.sdi",
                  [f"{DATA}/CURHOM_1.zmatrix",
                   f"{DATA}/CURHOM_2_13_tors.zmatrix"], "none"),
    "Famotidine": ("Famotidine", f"{DATA}/Famotidine.sdi",
                   [f"{DATA}/FOGVIG03_1.zmatrix"], "none"),
    "Selexipag": ("Selexipag", f"{DATA}/Selexipag/Selexipag.sdi",
                  [f"{DATA}/Selexipag/selexipag_1.zmatrix",
                   f"{DATA}/Selexipag/selexipag_2.zmatrix"], "S2"),
    "Sorbitol": ("Sorbitol", f"{DATA}/100_d-sorbitol/GLUCIT03_refit.sdi",
                 [f"{DATA}/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
                  for i in (1, 2, 3)], "REJECT"),
}
N = 64
fails = []


def build(name, sdi, zms):
    s = Structure(name=name, ignore_H_atoms=True)
    s.add_data(sdi, source="DASH")
    for z in zms:
        s.add_zmatrix(z)
    s.get_total_degrees_of_freedom(verbose=False)
    return s


def make_swarm(struct):
    return S.Swarm(struct, n_particles=N, n_swarms=4, global_update=False,
                   global_update_freq=100, inertia="ranked",
                   inertia_bounds=(0.4, 0.9), c1=1.5, c2=1.5,
                   limit_velocity=True, vmax=1.0)


def frag_blocks(st, fi, wrap, tcols_abs):
    """Every column group of one fragment, for a whole-block swap.

    WRAP=0 splits BOTH translations and torsions into all-sines-then-all-cosines
    blocks, so a fragment's translation block is two disjoint ranges, not one.
    Swapping only the sines leaves an inconsistent sin/cos pair (residual
    exactly 2.0) - the same trap documented as D1/D2 in PSO_ASU_notes.md. Column
    ranges come from permutation.torsion_columns so the test cannot disagree
    with the module about the layout.
    """
    out = []
    pos = np.asarray(st["frags"][fi]["pos"])
    out.append(pos)
    if not wrap:
        out.append(st["n_pos"] + pos)          # cosine partners of translation
    rot = st["frags"][fi]["rot"]
    if rot is not None:
        out.append(np.asarray(rot))
    tc = np.asarray(tcols_abs[fi])
    if tc.size:
        out.append(tc)
    return out


print("=" * 80)
print("1. DETECTION  (a false accept corrupts the objective silently)")
print("=" * 80)
structs = {}
for label, (name, sdi, zms, expect) in CASES.items():
    st = build(name, sdi, zms)
    structs[label] = st
    print(f"\n{label}  (expect: {expect})")
    groups = P.detect_groups(st.zmatrices, verbose=True)
    got = ("S%d" % len(groups[0])) if groups else "none"
    if expect == "REJECT":
        ok = not groups
    elif expect == "none":
        ok = not groups
    else:
        ok = got == expect
    print(f"  -> {'PASS' if ok else 'FAIL'}: got {got}")
    if not ok:
        fails.append(f"{label}: expected {expect}, got {got} ({groups})")

print()
print("=" * 80)
print("2. NO-OP BIT-IDENTITY  and  3. SWAP INVARIANCE")
print("=" * 80)

for label, (name, sdi, zms, expect) in CASES.items():
    struct = structs[label]
    for wrap in (True, False):
        os.environ["GALLOP_PSO_WRAP"] = "1" if wrap else "0"
        os.environ["GALLOP_PSO_QUAT"] = "1"
        sw = make_swarm(struct)
        ext, intn = sw.get_initial_positions()
        ext = np.asarray(ext, dtype=np.float64)[:N]
        intn = np.asarray(intn, dtype=np.float64)[:N]
        vec = np.asarray(sw.get_position_from_dof(ext, intn), dtype=np.float64)
        st = sw._asu_setup()

        # --- 2. no-op: force the empty-group case and compare bit-for-bit
        sw._perm_groups_cache = []
        a = sw._minimal_image(vec[:1], vec)
        b = P.permutation_minimal_image(sw, vec[:1], vec)
        same = np.array_equal(a, b)
        if not same:
            fails.append(f"{label} WRAP={int(wrap)}: no-op not bit-identical "
                         f"(max|diff| {np.abs(a - b).max():.3e})")
        print(f"\n{label} WRAP={int(wrap)}: no-op bit-identical = {same}")

        # --- real detection
        sw._perm_groups_cache = None
        groups = P.groups_for(sw)
        if not groups:
            print("  (no identical copies -> swap check not applicable)")
            continue
        g = groups[0]
        tcols_abs = P.torsion_columns(struct.zmatrices, st, wrap)
        c0 = frag_blocks(st, g[0], wrap, tcols_abs)
        c1 = frag_blocks(st, g[1], wrap, tcols_abs)

        # --- 3. swap the two copies' whole blocks (placement + torsions)
        swapped = vec.copy()
        assert len(c0) == len(c1), (c0, c1)
        for cols0, cols1 in zip(c0, c1):
            if len(cols0) != len(cols1) or len(cols0) == 0:
                fails.append(f"{label}: block column mismatch {cols0} {cols1}")
                break
            swapped[:, cols0] = vec[:, cols1]
            swapped[:, cols1] = vec[:, cols0]
        # SG-only rule cannot repair a cross-copy swap; the permutation must
        d_sg = np.abs(sw._minimal_image(swapped, vec) - vec).max()
        out = P.permutation_minimal_image(sw, swapped, vec)
        d_perm = np.abs(out - vec).max()
        print(f"  swap invariance: SG-only residual {d_sg:.3e} -> "
              f"with permutation {d_perm:.3e}")
        if d_perm > 1e-6:
            fails.append(f"{label} WRAP={int(wrap)}: swap residual "
                         f"{d_perm:.3e} > 1e-6")

print()
print("=" * 80)
if fails:
    print("FAIL:")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("PASS: detection, no-op bit-identity and swap invariance all hold")
