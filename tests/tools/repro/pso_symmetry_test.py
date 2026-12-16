"""Empirical symmetry audit of the torsion parametrisation.

For each structure:
  1. builds a realistic reference structure (short local optimisation),
  2. calibrates the mapping between the refinable torsion coordinate and the
     physical dihedral (theta_ref per torsion, and the slope),
  3. tests, at the OBJECTIVE level, whether chi2 is invariant under
        - rotor shifts  phi_i -> phi_i + 2*pi/n   (n = 2,3,4,6)
        - the enantiomer/mirror map  phi -> -phi  (naive)
        - the calibrated mirror map   phi -> -phi - 2*theta_ref
  4. audits each refinable torsion geometrically: the downstream subtree, its
     element composition, and whether that subtree is symmetric about the bond
     axis under 2*pi/n rotations (n = 2,3,4,6).

    .venv/bin/python tests/tools/repro/pso_symmetry_test.py <dataset>
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

dataset = sys.argv[1]
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                    "gallop", "example_data")
DATASETS = {
    "verap": ("Verapamil", "Verap.sdi",
              ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]),
    "selexipag": ("Selexipag", "Selexipag/Selexipag.sdi",
                  ["Selexipag/selexipag_1.zmatrix", "Selexipag/selexipag_2.zmatrix"]),
}

import torch
from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd, geometry
from gallop.optim import Swarm, local, seed_everything

name, sdi, zms = DATASETS[dataset]
seed_everything(1234)
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    s.add_zmatrix(f"{DATA}/{z}")
s.get_total_degrees_of_freedom(verbose=False)

# ---------------------------------------------------------------- reference
# short local run to get a realistic reference structure (needs >= n_refl
# particles: local.py:774 profile-chi2 bug with fewer particles)
N = 4
N_RUN = max(300, len(s.hkl))
swarm = Swarm(s, n_particles=N_RUN, n_swarms=1)
ext0, int0 = swarm.get_initial_positions()
settings = local.get_minimiser_settings(s)
settings.update(dict(n_iterations=60, n_cooldown=20, save_CIF=False,
                     use_progress_bar=False, verbose=False))
res = local.minimise(s, external=np.asarray(ext0), internal=np.asarray(int0),
                     **settings)
best = int(np.argmin(res["chi_2"]))
ref_ext = np.tile(np.asarray(res["external"][best]).reshape(1, -1), (N, 1))
ref_int = np.tile(np.asarray(res["internal"][best]).reshape(1, -1), (N, 1))

tensors = chisqd_inputs.get_all_required_tensors(
    s, external=ref_ext, internal=ref_int, requires_grad=False, verbose=False)
zm_ref = tensors["zm"]
intt, chit = tensors["int_tensors"], tensors["chisqd_tensors"]


def chisq(internal):
    """chi2 for a modified internal tensor, same placement."""
    t = torch.as_tensor(internal, dtype=torch.float32, device="cuda")
    z = dict(zm_ref, internal=t)
    with torch.no_grad():
        c = chisqd.get_chisqd(zm=z, int_tensors=intt, chisqd_tensors=chit)
    return c.detach().cpu().numpy().reshape(-1)


def coords(internal):
    """Cartesian coords (n_atoms, 3) for the first sample."""
    t = torch.as_tensor(internal, dtype=torch.float32, device="cuda")
    z = dict(zm_ref, internal=t)
    with torch.no_grad():
        c = geometry.get_asymmetric_coords(**z)
    return c[0].detach().cpu().numpy()


def dihedral(p0, p1, p2, p3):
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    m = np.cross(n1, b2 / np.linalg.norm(b2))
    return np.arctan2(np.dot(m, n2), np.dot(n1, n2))


def _np(x):
    if hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# torsion list: (fragment, atom index within fragment, internal column)
tors_info = []
for i, zobj in enumerate(s.zmatrices):
    refs = _np(zm_ref["torsion_refinable_indices"][i]).reshape(-1)
    cols = _np(zm_ref["torsion"][i]).reshape(-1)
    for k, a in enumerate(refs):
        tors_info.append((i, int(a), int(cols[k])))
n_tors = len(tors_info)
print(f"{name}: {n_tors} refinable torsions", flush=True)

c_ref = chisq(ref_int)
base = float(c_ref.mean())
print(f"reference chi2 = {base:.2f}\n")

# ------------------------------------------------------------ calibration
xyz0 = coords(ref_int)
theta_ref, slope = {}, {}
for i, a, col in tors_info:
    b = int(_np(zm_ref["bond_connection"][i])[a])
    ang = int(_np(zm_ref["angle_connection"][i])[a])
    tor = int(_np(zm_ref["torsion_connection"][i])[a])
    d0 = dihedral(xyz0[tor], xyz0[ang], xyz0[b], xyz0[a])
    probe = ref_int.copy()
    probe[:, col] += 0.3
    xyz1 = coords(probe)
    d1 = dihedral(xyz1[tor], xyz1[ang], xyz1[b], xyz1[a])
    dd = np.arctan2(np.sin(d1 - d0), np.cos(d1 - d0))
    sgn = 1.0 if dd > 0 else -1.0
    slope[col] = sgn
    theta_ref[col] = d0

# --------------------------------------------------------------- rotors
# A torsion rotates its atom's subtree about the B-C bond (the bond between the
# atom's angle-parent B and bond-parent C) - NOT about the C-a bond.
def subtree_of(a, parents, kids):
    sub, stack = [], [a]
    while stack:
        j = stack.pop()
        sub.append(j)
        stack.extend(kids[j])
    return sub


def rot_axis(xyz, i, a, parents, angles):
    C = int(parents[a])
    B = int(angles[a])
    d = xyz[C] - xyz[B]
    return xyz[C], d / np.linalg.norm(d)


def nfold_ok(pts, elems, axis_p, axis_d, n, tol=5e-3):
    ang = 2 * np.pi / n
    K = np.array([[0, -axis_d[2], axis_d[1]],
                  [axis_d[2], 0, -axis_d[0]],
                  [-axis_d[1], axis_d[0], 0]])
    Rm = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
    rot = (pts - axis_p) @ Rm.T + axis_p
    used = [False] * len(pts)
    for p, e in zip(rot, elems):
        bj, bd = -1, 1e9
        for jj, (q, e2) in enumerate(zip(pts, elems)):
            if used[jj] or e2 != e:
                continue
            dd = np.linalg.norm(p - q)
            if dd < bd:
                bj, bd = jj, dd
        if bd > tol:
            return False
        used[bj] = True
    return True


print(f"{'tors':>4s} {'frag/atom':>9s} {'subtree':>12s} {'geo n':>5s} "
      f"{'chi2 hits (rel dev of near hits)':>36s}")
results = []
for i, a, col in tors_info:
    parents = _np(zm_ref["bond_connection"][i])
    angles = _np(zm_ref["angle_connection"][i])
    n_at = len(parents)
    kids = {j: [] for j in range(n_at)}
    for j in range(3, n_at):
        kids[int(parents[j])].append(j)
    sub = subtree_of(a, parents, kids)
    elems = [s.zmatrices[i].elements_no_H[j] for j in sub]
    axis_p, axis_d = rot_axis(xyz0, i, a, parents, angles)
    geo_n = 1
    for n in (2, 3, 4, 6):
        if nfold_ok(xyz0[sub], elems, axis_p, axis_d, n):
            geo_n = n
            break
    devs = {}
    for n in (2, 3, 4, 6):
        probe = ref_int.copy()
        probe[:, col] += 2 * np.pi / n
        devs[n] = abs(float(chisq(probe).mean()) - base) / base
    hits = [n for n, d in devs.items() if d < 1e-5]
    near = {n: f"{d:.1e}" for n, d in devs.items() if d < 0.05}
    sub_txt = "".join(sorted(elems)) if len(elems) <= 10 else f"{len(elems)} atoms"
    print(f"{col:4d} {i}/{a:<7d} {sub_txt:>12s} {geo_n:5d} "
          f"{str(hits) + ' ' + str(near):>36s}", flush=True)
    results.append(dict(frag=i, atom=a, col=col,
                        subtree=[int(x) for x in sub], elements=list(elems),
                        geo_n=int(geo_n), chi2_rotor_hits=[int(x) for x in hits],
                        devs={int(k): float(v) for k, v in devs.items()},
                        theta_ref=float(theta_ref[col]),
                        slope=float(slope[col])))

# ---- joint sibling-rotor test: identical children of a common parent --------
# e.g. a CF3: shifting all three F torsion columns by 120 deg permutes the F's.
print("\njoint sibling-rotor tests (identical children about the parent bond):")
joint = []
for i, zobj in enumerate(s.zmatrices):
    parents = _np(zm_ref["bond_connection"][i])
    angles = _np(zm_ref["angle_connection"][i])
    n_at = len(parents)
    kids = {j: [] for j in range(n_at)}
    for j in range(3, n_at):
        kids[int(parents[j])].append(j)
    cols_by_atom = {a: c for (ii, a, c) in tors_info if ii == i}
    elems_all = zobj.elements_no_H
    for a in range(3, n_at):
        ch = kids[a]
        if len(ch) < 2:
            continue
        es = [elems_all[c] for c in ch]
        if len(set(es)) != 1:
            continue
        cols = [cols_by_atom.get(c) for c in ch]
        axis_p = xyz0[a]
        d = xyz0[a] - xyz0[int(parents[a])]
        axis_d = d / np.linalg.norm(d)
        pts, pel = [], []
        for c in ch:
            for j in subtree_of(c, parents, kids):
                pts.append(xyz0[j])
                pel.append(elems_all[j])
        pts, pel = np.array(pts), pel
        n = len(ch)
        geo = nfold_ok(pts, pel, axis_p, axis_d, n) if n in (2, 3, 4, 6) else False
        if cols and all(c is not None for c in cols):
            probe = ref_int.copy()
            for c in cols:
                probe[:, c] += 2 * np.pi / n
            dev = abs(float(chisq(probe).mean()) - base) / base
        else:
            dev = float("nan")
        print(f"  frag {i} atom {a}: {n} x {es[0]} children {ch}, geo n-fold {geo}, "
              f"chi2 rel dev {dev:.2e}", flush=True)
        joint.append(dict(frag=i, atom=a, children=[int(c) for c in ch],
                          element=es[0], n=int(n), geo_nfold=bool(geo),
                          chi2_rel_dev=float(dev)))

# --------------------------------------------------------------- mirror
# theta(phi) = theta_ref + slope*(phi - phi0); mirror means theta' = -theta
#   => phi' = 2*phi0 - phi - 2*theta_ref/slope
probe_naive = -ref_int
probe_calib = np.zeros_like(ref_int)
for i, a, col in tors_info:
    phi0 = ref_int[0, col]
    probe_calib[:, col] = 2*phi0 - ref_int[:, col] - 2*theta_ref[col]/slope[col]
print(f"\nmirror tests (relative chi2 change):")
print(f"  phi -> -phi                : {abs(float(chisq(probe_naive).mean()) - base)/base:.3e}")
print(f"  phi -> -phi - 2*theta_ref  : {abs(float(chisq(probe_calib).mean()) - base)/base:.3e}")

# structural check of the calibrated mirror: measured dihedrals should negate
xyz_m = coords(probe_calib)
worst = 0.0
for i, a, col in tors_info:
    b = int(_np(zm_ref["bond_connection"][i])[a])
    ang = int(_np(zm_ref["angle_connection"][i])[a])
    tor = int(_np(zm_ref["torsion_connection"][i])[a])
    d0 = dihedral(xyz0[tor], xyz0[ang], xyz0[b], xyz0[a])
    dm = dihedral(xyz_m[tor], xyz_m[ang], xyz_m[b], xyz_m[a])
    worst = max(worst, abs(np.arctan2(np.sin(dm + d0), np.cos(dm + d0))))
print(f"  structural: max |D(mirror) + D(orig)| = {worst:.2e} rad")
print("  per-torsion dihedral check (D0, D_mirror, D0+D_mirror):")
for i, a, col in tors_info[:6]:
    b = int(_np(zm_ref["bond_connection"][i])[a])
    ang = int(_np(zm_ref["angle_connection"][i])[a])
    tor = int(_np(zm_ref["torsion_connection"][i])[a])
    d0 = dihedral(xyz0[tor], xyz0[ang], xyz0[b], xyz0[a])
    dm = dihedral(xyz_m[tor], xyz_m[ang], xyz_m[b], xyz_m[a])
    print(f"    col {col:3d}: D0 {d0:+.3f} D_m {dm:+.3f} sum "
          f"{np.arctan2(np.sin(dm + d0), np.cos(dm + d0)):+.3f} "
          f"(theta_ref {theta_ref[col]:+.3f}, slope {slope[col]:+.0f})")

outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "pso_bench_results")
os.makedirs(outdir, exist_ok=True)
path = os.path.join(outdir, f"{dataset}_symmetry_audit.json")
with open(path, "w") as f:
    json.dump(dict(dataset=dataset, n_tors=n_tors, base_chi2=base,
                   torsions=results,
                   mirror_naive_rel=abs(float(chisq(probe_naive).mean()) - base)/base,
                   mirror_calib_rel=abs(float(chisq(probe_calib).mean()) - base)/base,
                   mirror_struct_worst=float(worst), joint_rotors=joint),
              f, indent=1)
print(f"\nwrote {path}")
