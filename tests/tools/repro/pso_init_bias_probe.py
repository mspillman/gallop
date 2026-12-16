"""Is the old initialisation biased for or against the true orientation?

The pre-Haar init drew every DoF from one Latin hypercube, so the quaternion
components were uniform in [-0.5, 0.5)^4 and only normalised when the position
vector was encoded. Normalising a uniform 4-cube induces a rotation density
proportional to l(u)^4, where l(u) = 1/max_i |u_i| is the length of the ray from
the origin to the cube boundary along u. Corner-like quaternions (all four
components comparable, i.e. rotations near 120 deg about a body diagonal) are
over-sampled; axis-like ones (one component dominant - which includes the
identity, u = (1,0,0,0)) are under-sampled.

So the old init has a preferred "direction" in SO(3). If the true structure's
orientation sits in a low-density region, that init systematically start
particles far from the answer, and switching to Haar would help - which is one
candidate explanation for verapamil (Haar much better) versus selexipag (Haar
marginally worse, within noise).

This script harvests the solutions of one run under the best conditions in the
batch, then compares, at those orientations:
  * the biased-init density ratio l(u_s)^4 / E[l^4]  (<1 = init avoids the answer)
  * the fraction of init samples within theta of the solution orientation,
    for the biased init, Haar, and the analytic Haar value (theta - sin theta)/pi
which also verifies that the Haar sampler really is Haar.

Run:  .venv/bin/python tests/tools/repro/pso_init_bias_probe.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "gallop", "example_data")

# best verapamil conditions in the batch (haar_asu_on, 16/60 solutions pooled)
os.environ.update(GALLOP_PSO_WRAP="0", GALLOP_PSO_QUAT="0",
                  GALLOP_PSO_HAAR="1", GALLOP_PSO_ASU="1")

N_PARTICLES, N_SWARMS, N_ITERS = 20000, 20, 10   # 20 swarms x 1000 particles
THRESH, SEED, VMAX = 100.0, 1234, 1.0
THETAS = [10.0, 20.0, 30.0, 45.0]


def build():
    from gallop.core.crystal import Crystal

    s = Crystal(name="Verapamil", ignore_H_atoms=True)
    s.add_data(f"{DATA}/Verap.sdi", source="DASH")
    s.add_zmatrix(f"{DATA}/CURHOM_1.zmatrix")
    s.add_zmatrix(f"{DATA}/CURHOM_2_13_tors.zmatrix")
    s.get_total_degrees_of_freedom(verbose=False)
    return s


def make_swarm(s):
    from gallop.optim import Swarm

    return Swarm(s, n_particles=N_PARTICLES, n_swarms=N_SWARMS,
                 global_update=False, global_update_freq=100,
                 inertia="ranked", inertia_bounds=(0.4, 0.9),
                 c1=1.5, c2=1.5, limit_velocity=True, vmax=VMAX)


def initial_external(s, haar):
    from gallop.optim import seed_everything

    os.environ["GALLOP_PSO_HAAR"] = "1" if haar else "0"
    seed_everything(SEED)
    sw = make_swarm(s)
    ext, _ = sw.get_initial_positions()
    return np.asarray(ext, dtype=float)


def harvest(s):
    from gallop.optim import local, seed_everything

    seed_everything(SEED)
    sw = make_swarm(s)
    external, internal = sw.get_initial_positions()
    settings = local.get_minimiser_settings(s)
    settings.update(dict(save_CIF=False, use_progress_bar=False, verbose=False))
    # NOTE: start_time must be the fixed start of the run, as in pso_bench.py -
    # the minimiser uses it for its time budget, so a fresh timestamp per
    # iteration silently changes the protocol (and the results).
    t_start = time.time()
    for i in range(N_ITERS):
        res = local.minimise(s, external=np.asarray(external),
                             internal=np.asarray(internal), run=i,
                             start_time=t_start, **settings)
        external, internal = sw.update_position(result=res, verbose=False)
    # the bench counts the swarm's ACCUMULATED personal best, not the last
    # iteration's refined chi2 - take both the chi2 and the positions from the
    # pbest arrays so the harvest reproduces the bench's solution count
    chi = np.asarray(sw.best_chi_2, dtype=float)
    pbest_ext, _ = sw.get_new_external_internal(
        np.asarray(sw.particle_best_position, dtype=float))
    return chi, np.asarray(pbest_ext, dtype=float)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def axis_angle(u):
    u = unit(np.asarray(u, float))
    if u[3] < 0:
        u = -u
    ang = 2.0 * np.degrees(np.arctan2(np.linalg.norm(u[:3]), u[3]))
    ax = u[:3] / max(np.linalg.norm(u[:3]), 1e-12)
    return ang, ax


def main():
    s = build()
    n_pos = s.total_position_degrees_of_freedom
    n_rot = s.total_rotation_degrees_of_freedom
    # rotation columns in the EXTERNAL array, and which fragments have them
    rot_blocks, kq = [], 0
    for zobj in s.zmatrices:
        if getattr(zobj, "degrees_of_freedom", 0) >= 7 and n_rot:
            rot_blocks.append((kq, np.arange(n_pos + 4*kq, n_pos + 4*kq + 4)))
            kq += 1
        else:
            rot_blocks.append((None, None))

    print("harvesting solutions ...", flush=True)
    chi, ext = harvest(s)
    sub = N_PARTICLES // N_SWARMS
    idx = [int(j*sub + np.argmin(chi[j*sub:(j+1)*sub])) for j in range(N_SWARMS)]
    sol = [(j, float(chi[j*sub:(j+1)*sub].min()), ext[i])
           for j, i in enumerate(idx) if chi[j*sub:(j+1)*sub].min() < THRESH]
    print(f"  solutions (chi2 < {THRESH:g}): {len(sol)}/{N_SWARMS} "
          f"| best {chi.min():.2f}")
    if not sol:
        print("  no solutions - nothing to test")
        return 1

    print("sampling initialisations ...", flush=True)
    init = {h: initial_external(s, h) for h in (0, 1)}
    for h, ext_i in init.items():
        print(f"  GALLOP_PSO_HAAR={h}: {ext_i.shape[0]} particles")

    for k, cols in rot_blocks:
        if cols is None:
            continue
        q_sol = unit(np.array([e[cols] for _, _, e in sol]))
        print(f"\n=== fragment {k} (external cols {cols[0]}..{cols[-1]}) ===")
        ang, ax = axis_angle(q_sol[0])
        print(f"  solution orientation (first solution): {ang:6.1f} deg about "
              f"({ax[0]:+.3f}, {ax[1]:+.3f}, {ax[2]:+.3f})")
        axis_like = float(np.abs(ax).max())
        print(f"  |max axis component| = {axis_like:.3f} "
              f"(1.0 = rotation about a coordinate axis, 0.577 = body diagonal)")
        u_s = unit(q_sol)
        l_s = 1.0 / np.abs(u_s).max(axis=1)
        print(f"  solutions' l(u) = {np.round(l_s, 3).tolist()} "
              f"(l = 1/max|u_i|; identity/axis-like = 1, body diagonal = 2)")

        for h, label in ((0, "biased (LHC 4-cube)"), (1, "Haar")):
            u_i = unit(init[h][:, cols])
            l_i = 1.0 / np.abs(u_i).max(axis=1)
            dens = l_i**4
            if h == 0:
                # the biased init's rotation density is proportional to l(u)^4,
                # so this ratio IS a sampling-density ratio (>1 = the init
                # over-samples the solution orientation, <1 = it avoids it)
                ratios = l_s**4 / dens.mean()
                print(f"  {label:20s} density ratio at solutions "
                      f"{np.round(ratios, 2).tolist()}   "
                      f"(<1 = init avoids the answer)")
            else:
                print(f"  {label:20s} uniform by construction "
                      f"(mean l^4 = {dens.mean():.3f})")
        for h, label in ((0, "biased"), (1, "Haar")):
            u_i = unit(init[h][:, cols])
            dot = np.abs(np.einsum("sj,ij->si", u_s, u_i)).clip(-1, 1)
            theta = 2.0 * np.degrees(np.arccos(dot))          # [S, I]
            print(f"  {label:7s} " + " | ".join(
                f"<{t:2.0f}deg {np.mean(theta < t, axis=1).mean():6.3%}"
                for t in THETAS))
        print("  analytic " + " | ".join(
            f"<{t:2.0f}deg {((np.radians(t) - np.sin(np.radians(t)))/np.pi):6.3%}"
            for t in THETAS) + "   (Haar, (theta - sin theta)/pi)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
