"""Langevin / annealing probe against the Adam+PSO baseline.

    .venv/bin/python tests/tools/repro/langevin_probe.py <arm> <seed> [sigma] \
        [n_particles] [cycles] [steps] [thresh]

Arms
----
  adam                  Adam only, 20 x 500 steps, moments reset each cycle
  adam_reheat           Adam + per-particle reheat (moments reset + 3x lr)
  pso_q10               the real Swarm+local.minimise, quarter... 0.10-turn clamp
  pso_orig              the real Swarm+local.minimise, pre-change configuration
  langevin_static       Adam + isotropic noise, constant sigma
  langevin_anneal       Adam + isotropic noise, geometric anneal sigma0 -> sigma0/10
  langevin_anneal_reheat  anneal + per-particle reheat (3x sigma, moments reset)

Design decisions (agreed before implementation)
-----------------------------------------------
* Noise is **isotropic** (not Adam-preconditioned) for the first pass. If it is
  clearly mis-scaled across DoF types, precondition by sqrt(v_hat) later.
* Langevin **wraps the Adam step**: one Adam step, then one noise injection.
  This keeps the adaptive preconditioner and makes every arm share the same
  local optimiser; only the global move differs.
* Reheat is tested **without noise** (adam_reheat) so any Langevin win cannot be
  attributed to reheat alone.

Noise units
-----------
sigma is in TURNS, matching the clamp sweep: translations get `sigma` turns,
torsions `2*pi*sigma` radians, quaternions tangent noise of
`quat_scale*sigma` (default 2.0, mirroring the clamp's quat:translation ratio)
followed by renormalisation. All three are periodic/normalised projections, so
the state cannot drift off its manifold.

Fairness
--------
Every arm gets the same initial particles (one Haar+LHC draw per seed), the same
10,000 gradient evaluations (20 cycles x 500 steps), the same Adam resets per
cycle, the same 1cycle learning-rate schedule, the same xlogx loss as
`local.minimise`, and the same solve metric: N particles split into groups of
1000, a group counts as solved if its best chi2 is below the threshold (exactly
the PSO harness's subswarm metric).
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd
from gallop.optim import Swarm, local, seed_everything

DEV = torch.device("cuda")
DATA = "gallop/example_data"
DATASETS = {
    "verap": ("Verapamil", f"{DATA}/Verap.sdi",
              [f"{DATA}/CURHOM_1.zmatrix", f"{DATA}/CURHOM_2_13_tors.zmatrix"]),
    "sorb": ("Sorbitol", f"{DATA}/100_d-sorbitol/GLUCIT03_refit.sdi",
             [f"{DATA}/100_d-sorbitol/GLUCIT03_{i}.zmatrix" for i in (1, 2, 3)]),
}
dataset = os.environ.get("LANG_DATASET", "verap")
arm = sys.argv[1]
seed = int(sys.argv[2])
sigma = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
CYCLES = int(sys.argv[5]) if len(sys.argv) > 5 else 20
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 500
THRESH = float(sys.argv[7]) if len(sys.argv) > 7 else 100.0
GROUP = 1000
PATIENCE = 200
REHEAT_STEPS = 100
REHEAT_FACTOR = 3.0
QUAT_SCALE = 2.0
OUTDIR = os.environ.get(
    "LANG_OUTDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "langevin_results"))
os.makedirs(OUTDIR, exist_ok=True)

name, sdi, zms = DATASETS[dataset]
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(sdi, source="DASH")
for z in zms:
    s.add_zmatrix(z)
s.get_total_degrees_of_freedom(verbose=False)
n_pos = s.total_position_degrees_of_freedom
n_rot = s.total_rotation_degrees_of_freedom
n_tors = s.total_internal_degrees_of_freedom
assert N % GROUP == 0
n_groups = N // GROUP
settings = local.get_minimiser_settings(s)
settings.update(dict(save_cif=False, use_progress_bar=False, verbose=False))
LR = settings["learning_rate"]
LOSS = settings["loss"]
N_ITER = settings["n_iterations"]
N_COOL = settings["n_cooldown"]
B_BOUNDS = {"upperb1": 0.95, "lowb1": 0.85, "upperb2": 0.9, "lowb2": 0.9}


def lr_betas(step):
    """Replica of local.adjust_lr_1_cycle's (lr, b1, b2) in closed form."""
    low, high = LR / 10, LR
    final, total = N_ITER - N_COOL, N_ITER
    inc = (high - low) / (final // 2)
    b1_inc = (B_BOUNDS["upperb1"] - B_BOUNDS["lowb1"]) / (final // 2)
    b2_inc = (B_BOUNDS["upperb2"] - B_BOUNDS["lowb2"]) / (final // 2)
    final_inc = low / (total - final)
    if step < final // 2:
        return (inc * step + low,
                B_BOUNDS["upperb1"] - b1_inc * step,
                B_BOUNDS["lowb2"] + b2_inc * step)
    if step <= final:
        return (inc * (final // 2) + low - inc * (step - final // 2),
                B_BOUNDS["lowb1"] + b1_inc * (step - final // 2),
                B_BOUNDS["upperb2"] - b2_inc * (step - final // 2))
    return (low - final_inc * (step - final),
            B_BOUNDS["upperb1"], B_BOUNDS["lowb2"])


def initial_particles():
    """One Haar+LHC draw per seed, shared by every arm (paired comparison)."""
    os.environ.update(GALLOP_PSO_WRAP="1", GALLOP_PSO_QUAT="1",
                      GALLOP_PSO_HAAR="1", GALLOP_PSO_ASU="1")
    seed_everything(seed)
    sw = Swarm(s, n_particles=N, n_swarms=n_groups, global_update=False,
               global_update_freq=100, inertia="ranked",
               inertia_bounds=(0.4, 0.9), c1=1.5, c2=1.5,
               limit_velocity=True, vmax=1.0)
    ext, intn = sw.get_initial_positions()
    return np.asarray(ext, dtype=np.float64), np.asarray(intn, dtype=np.float64)


def group_stats(best_chi):
    """(n_solved, group minima) using the PSO harness's subswarm metric."""
    best = np.asarray(best_chi, dtype=np.float64)
    mins = [float(best[i * GROUP:(i + 1) * GROUP].min())
            for i in range(n_groups)]
    return int(sum(m < THRESH for m in mins)), mins


def apply_noise(ext, intn, sig, quat_scale=QUAT_SCALE):
    """Periodic / manifold projections applied with the noise, under no_grad."""
    Nn = ext.shape[0]
    dev, dt = ext.device, ext.dtype
    if n_pos:
        ext[:, :n_pos] = (ext[:, :n_pos]
                          + torch.randn(Nn, n_pos, device=dev, dtype=dt)
                          * sig[:, None]) % 1.0
    if n_rot:
        for k in range(n_rot // 4):
            a = n_pos + 4 * k
            q = ext[:, a:a + 4]
            xi = torch.randn_like(q)
            xi = xi - (xi * q).sum(dim=1, keepdim=True) * q
            q = q + xi * (sig * quat_scale)[:, None]
            q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
            sgn = torch.where(q[:, :1] < 0, torch.full_like(q[:, :1], -1.0),
                              torch.ones_like(q[:, :1]))
            ext[:, a:a + 4] = q * sgn
    if n_tors:
        intn += (torch.randn(Nn, n_tors, device=dev, dtype=dt)
                 * (sig * (2 * np.pi))[:, None])
        intn.copy_(torch.remainder(intn + np.pi, 2 * np.pi) - np.pi)


def run_manual(with_noise, anneal, reheat):
    """Adam (optionally + noise, annealing and/or reheat) on a shared initial set."""
    ext_np, int_np = initial_particles()
    ext = torch.tensor(ext_np, dtype=torch.float32, device=DEV,
                       requires_grad=True)
    intn = torch.tensor(int_np, dtype=torch.float32, device=DEV,
                        requires_grad=True)
    t = chisqd_inputs.get_all_required_tensors(
        s, external=ext_np, internal=int_np, n_samples=N, device=DEV,
        dtype=torch.float32, verbose=False, requires_grad=True)
    zm = t["zm"]
    # get_all_required_tensors built its own leaves; use ours so the optimizer
    # owns the parameters. Same values, same dtype/device.
    zm["external"] = ext
    zm["internal"] = intn
    tensors = dict(t, zm=zm)

    m_e = torch.zeros_like(ext)
    v_e = torch.zeros_like(ext)
    m_i = torch.zeros_like(intn)
    v_i = torch.zeros_like(intn)
    best = torch.full((N,), float("inf"), device=DEV)
    last_improve = torch.zeros(N, dtype=torch.long, device=DEV)
    reheat_until = torch.zeros(N, dtype=torch.long, device=DEV)
    per_iter = []
    t0 = time.time()

    for cycle in range(CYCLES):
        m_e.zero_(); v_e.zero_(); m_i.zero_(); v_i.zero_()
        for step in range(STEPS):
            lr, b1, b2 = lr_betas(step)
            ext.grad = None
            intn.grad = None
            ch = chisqd.get_chisqd(**tensors)
            L = local.get_loss(ch, 0, LOSS, "min_chisqd")
            L.backward()

            gstep = cycle * STEPS + step
            with torch.no_grad():
                improved = ch < best
                best = torch.minimum(best, ch)
                last_improve = torch.where(improved, gstep, last_improve)

                mult = torch.ones(N, device=DEV)
                active = gstep < reheat_until
                mult = torch.where(active, torch.full_like(mult, REHEAT_FACTOR),
                                   mult)
                if reheat:
                    stuck = (~active) & (gstep - last_improve >= PATIENCE)
                    if stuck.any():
                        # restart the local optimiser for stuck particles
                        m_e[stuck] = 0; v_e[stuck] = 0
                        m_i[stuck] = 0; v_i[stuck] = 0
                        reheat_until = torch.where(
                            stuck, torch.full_like(reheat_until,
                                                   gstep + REHEAT_STEPS),
                            reheat_until)
                        last_improve = torch.where(
                            stuck, torch.full_like(last_improve, gstep),
                            last_improve)
                        mult = torch.where(
                            stuck, torch.full_like(mult, REHEAT_FACTOR), mult)

                bc1, bc2 = 1 - b1, 1 - b2
                # One Adam step, scaled per particle by `mult` (1 normally, 3
                # during reheat). This is the only place the parameters move
                # before the noise injection.
                for p, m, v in ((ext, m_e, v_e), (intn, m_i, v_i)):
                    g = p.grad
                    m.mul_(b1).add_(g, alpha=bc1)
                    v.mul_(b2).addcmul_(g, g, value=bc2)
                    mhat = m / (1 - b1 ** (step + 1))
                    vhat = v / (1 - b2 ** (step + 1))
                    p.add_((mhat / (vhat.sqrt() + 1e-8)) * mult[:, None],
                           alpha=-lr)

                if with_noise:
                    sched = 1.0
                    if anneal:
                        frac = gstep / max(CYCLES * STEPS - 1, 1)
                        sched = (0.1) ** frac          # sigma0 -> sigma0/10
                    sig = torch.full((N,), sigma * sched, device=DEV,
                                     dtype=torch.float32) * mult
                    apply_noise(ext, intn, sig)

            # clip/guard: keep gradients from accumulating next step
            ext.grad = None
            intn.grad = None

        solved, mins = group_stats(best.cpu().numpy())
        per_iter.append(dict(cycle=cycle, n_solved=solved,
                             best=float(min(mins)), group_min=mins,
                             t=time.time() - t0))
        print(f"  cycle {cycle}: best {min(mins):9.2f} | solved {solved:3d}/"
              f"{n_groups} | {time.time() - t0:5.1f}s", flush=True)

    solved, mins = group_stats(best.cpu().numpy())
    first = [None] * n_groups
    for rec in per_iter:
        for gi, m in enumerate(rec["group_min"]):
            if first[gi] is None and m < THRESH:
                first[gi] = rec["cycle"]
    out = dict(dataset=dataset, arm=arm, seed=seed, sigma=sigma, N=N,
               cycles=CYCLES, steps=STEPS, thresh=THRESH, group=GROUP,
               n_solved=solved, group_min=mins, per_cycle=per_iter,
               wall_s=time.time() - t0,
               first_solved=first, complete=True,
               env={k: v for k, v in sorted(os.environ.items())
                    if k.startswith("GALLOP_")})
    here = os.path.join(OUTDIR, f"{dataset}_{arm}_sig{sigma}_seed{seed}.json")
    with open(here, "w") as f:
        json.dump(out, f, indent=1)
    print(f"RESULT {dataset} {arm} seed={seed} sig={sigma}: "
          f"{solved}/{n_groups} | best {min(mins):.2f} | "
          f"wall {time.time() - t0:.0f}s", flush=True)


def run_pso(arm_name):
    """The real Swarm + local.minimise baseline, on the same initial particles."""
    # shared initial draw first (Haar on), then the arm's update flags
    ext_np, int_np = initial_particles()
    if arm_name == "pso_orig":
        os.environ.update(GALLOP_PSO_WRAP="0", GALLOP_PSO_QUAT="0",
                          GALLOP_PSO_HAAR="0", GALLOP_PSO_ASU="0")
        vmax = 1.0
    else:                                   # pso_q10
        os.environ.update(GALLOP_PSO_WRAP="1", GALLOP_PSO_QUAT="1",
                          GALLOP_PSO_HAAR="1", GALLOP_PSO_ASU="1")
        vmax = 0.4
    sw = Swarm(s, n_particles=N, n_swarms=n_groups, global_update=False,
               global_update_freq=100, inertia="ranked",
               inertia_bounds=(0.4, 0.9), c1=1.5, c2=1.5,
               limit_velocity=True, vmax=vmax)
    ext, intn = ext_np.copy(), int_np.copy()
    per_cycle = []
    t0 = time.time()
    for cycle in range(CYCLES):
        res = local.minimise(s, external=np.asarray(ext),
                             internal=np.asarray(intn), run=cycle,
                             start_time=t0, **settings)
        ext, intn = sw.update_position(result=res, verbose=False)
        solved, mins = group_stats(sw.best_chi_2)
        per_cycle.append(dict(cycle=cycle, n_solved=solved,
                              best=float(min(mins)), group_min=mins,
                              t=time.time() - t0))
        print(f"  cycle {cycle}: best {min(mins):9.2f} | solved {solved:3d}/"
              f"{n_groups} | {time.time() - t0:5.1f}s", flush=True)
    solved, mins = group_stats(sw.best_chi_2)
    first = [None] * n_groups
    for rec in per_cycle:
        for gi, m in enumerate(rec["group_min"]):
            if first[gi] is None and m < THRESH:
                first[gi] = rec["cycle"]
    out = dict(dataset=dataset, arm=arm_name, seed=seed, sigma=None, N=N,
               cycles=CYCLES, steps=STEPS, thresh=THRESH, group=GROUP,
               n_solved=solved, group_min=mins, per_cycle=per_cycle,
               wall_s=time.time() - t0, first_solved=first,
               complete=True,
               env={k: v for k, v in sorted(os.environ.items())
                    if k.startswith("GALLOP_")})
    here = os.path.join(OUTDIR, f"{dataset}_{arm_name}_seed{seed}.json")
    with open(here, "w") as f:
        json.dump(out, f, indent=1)
    print(f"RESULT {dataset} {arm_name} seed={seed}: {solved}/{n_groups} | "
          f"best {min(mins):.2f} | wall {time.time() - t0:.0f}s", flush=True)


if arm in ("pso_orig", "pso_q10"):
    run_pso(arm)
elif arm == "adam":
    run_manual(with_noise=False, anneal=False, reheat=False)
elif arm == "adam_reheat":
    run_manual(with_noise=False, anneal=False, reheat=True)
elif arm == "langevin_static":
    run_manual(with_noise=True, anneal=False, reheat=False)
elif arm == "langevin_anneal":
    run_manual(with_noise=True, anneal=True, reheat=False)
elif arm == "langevin_anneal_reheat":
    run_manual(with_noise=True, anneal=True, reheat=True)
else:
    sys.exit(f"unknown arm {arm!r}")
