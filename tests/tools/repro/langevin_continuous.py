"""Continuous-budget Langevin probe: one LR schedule, no restarts.

    .venv/bin/python tests/tools/repro/langevin_continuous.py <arm> <seed> [sigma] \
        [n_particles] [total_steps] [thresh]

Why this exists
---------------
`langevin_probe.py` mirrored PSO's structure (20 x 500 steps with Adam reset and
the 1cycle schedule restarted every cycle). That is fine for a PSO-budget
comparison but it is NOT a clean test of Langevin/reheat: the repeated 1cycle
restarts are themselves a restart/annealing schedule, entangled with the noise
schedule. This script removes that confound:

  * ONE continuous run of `total_steps` gradient evaluations;
  * ONE cosine LR decay (`LR -> LR/10`) over the whole run, no restarts;
  * Adam moments persist throughout;
  * one noise schedule over the whole run;
  * reheat uses a ramped envelope (not a square pulse) and a longer patience.

Arms
----
  adam_cont                no noise, no reheat
  adam_cont_reheat          reheat only (the no-noise control)
  langevin_cont_static     Adam + isotropic noise, constant sigma
  langevin_cont_anneal     Adam + isotropic noise, sigma0 -> sigma0/10 cosine
  langevin_cont_anneal_reheat  anneal + ramped reheat

Noise units and projections are the same as the PSO probe: sigma in TURNS,
translations `sigma`, torsions `2*pi*sigma`, quaternion tangent noise at
`2*sigma` components then renormalised. The metric is the PSO harness's:
N particles in groups of 1000, a group solved if its best chi2 < threshold.

Partial JSON is written every CHECKPOINT steps with complete=false, so results
land while the run is in progress.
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
sigma = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
TOTAL = int(sys.argv[5]) if len(sys.argv) > 5 else 10000
THRESH = float(sys.argv[6]) if len(sys.argv) > 6 else 100.0
GROUP = 1000
CHECKPOINT = 500
PATIENCE = 500          # steps without improvement before reheat
REHEAT_STEPS = 250      # envelope length
REHEAT_FACTOR = 3.0
QUAT_SCALE = 2.0
LR_START = 5e-2
LR_END = 5e-3
B1, B2, EPS = 0.9, 0.999, 1e-8
OUTDIR = os.environ.get(
    "LANG_CONT_OUTDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "langevin_continuous_results"))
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


def initial_particles():
    os.environ.update(GALLOP_PSO_WRAP="1", GALLOP_PSO_QUAT="1",
                      GALLOP_PSO_HAAR="1", GALLOP_PSO_ASU="1")
    seed_everything(seed)
    sw = Swarm(s, n_particles=N, n_swarms=n_groups, global_update=False,
               global_update_freq=100, inertia="ranked",
               inertia_bounds=(0.4, 0.9), c1=1.5, c2=1.5,
               limit_velocity=True, vmax=1.0)
    ext, intn = sw.get_initial_positions()
    return np.asarray(ext, dtype=np.float64), np.asarray(intn, dtype=np.float64)


def cosine_lr(t):
    """One clean decay over the whole run: LR_START -> LR_END."""
    frac = 0.5 * (1.0 + np.cos(np.pi * t / max(TOTAL - 1, 1)))
    return LR_END + (LR_START - LR_END) * frac


def group_stats(best_chi):
    best = np.asarray(best_chi, dtype=np.float64)
    mins = [float(best[i * GROUP:(i + 1) * GROUP].min())
            for i in range(n_groups)]
    return int(sum(m < THRESH for m in mins)), mins


def apply_noise(ext, intn, sig):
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
            q = q + xi * (sig * QUAT_SCALE)[:, None]
            q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
            sgn = torch.where(q[:, :1] < 0, torch.full_like(q[:, :1], -1.0),
                              torch.ones_like(q[:, :1]))
            ext[:, a:a + 4] = q * sgn
    if n_tors:
        intn += (torch.randn(Nn, n_tors, device=dev, dtype=dt)
                 * (sig * (2 * np.pi))[:, None])
        intn.copy_(torch.remainder(intn + np.pi, 2 * np.pi) - np.pi)


def run(with_noise, anneal, reheat):
    ext_np, int_np = initial_particles()
    ext = torch.tensor(ext_np, dtype=torch.float32, device=DEV,
                       requires_grad=True)
    intn = torch.tensor(int_np, dtype=torch.float32, device=DEV,
                        requires_grad=True)
    t = chisqd_inputs.get_all_required_tensors(
        s, external=ext_np, internal=int_np, n_samples=N, device=DEV,
        dtype=torch.float32, verbose=False, requires_grad=True)
    zm = t["zm"]
    zm["external"], zm["internal"] = ext, intn
    tensors = dict(t, zm=zm)

    m_e = torch.zeros_like(ext); v_e = torch.zeros_like(ext)
    m_i = torch.zeros_like(intn); v_i = torch.zeros_like(intn)
    best = torch.full((N,), float("inf"), device=DEV)
    last_improve = torch.zeros(N, dtype=torch.long, device=DEV)
    reheat_start = torch.full((N,), -10**9, dtype=torch.long, device=DEV)
    per_ckpt, t0 = [], time.time()
    path = os.path.join(
        OUTDIR,
        f"{dataset}_{arm}_sig{sigma}_seed{seed}.json")

    def write(complete):
        solved, mins = group_stats(best.cpu().numpy())
        first = [None] * n_groups
        for rec in per_ckpt:
            for gi, m in enumerate(rec["group_min"]):
                if first[gi] is None and m < THRESH:
                    first[gi] = rec["step"]
        out = dict(dataset=dataset, arm=arm, seed=seed, sigma=sigma, N=N,
                   total_steps=TOTAL, thresh=THRESH, group=GROUP,
                   lr=("cosine", LR_START, LR_END), complete=bool(complete),
                   n_solved=solved, group_min=mins, checkpoints=per_ckpt,
                   first_solved=first, wall_s=time.time() - t0,
                   env={k: v for k, v in sorted(os.environ.items())
                        if k.startswith("GALLOP_")})
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, path)

    for step in range(TOTAL):
        lr = cosine_lr(step)
        ext.grad = None
        intn.grad = None
        ch = chisqd.get_chisqd(**tensors)
        L = local.get_loss(ch, 0, "xlogx", "min_chisqd")
        L.backward()

        with torch.no_grad():
            improved = ch < best
            best = torch.minimum(best, ch)
            last_improve = torch.where(improved,
                                       torch.full_like(last_improve, step),
                                       last_improve)

            # reheat envelope: 1 -> 3 -> 1 over REHEAT_STEPS, triggered after
            # PATIENCE steps without a new best. Linear rise/fall, so there is
            # no discontinuity entering or leaving reheat.
            mult = torch.ones(N, device=DEV)
            if reheat:
                age = step - reheat_start
                in_window = (age >= 0) & (age < REHEAT_STEPS)
                phase = age.float() / REHEAT_STEPS
                env = 1.0 + (REHEAT_FACTOR - 1.0) * torch.sin(np.pi * phase)
                mult = torch.where(in_window, env, mult)
                stuck = (~in_window) & (step - last_improve >= PATIENCE)
                if stuck.any():
                    m_e[stuck] = 0; v_e[stuck] = 0
                    m_i[stuck] = 0; v_i[stuck] = 0
                    reheat_start = torch.where(
                        stuck, torch.full_like(reheat_start, step),
                        reheat_start)
                    last_improve = torch.where(
                        stuck, torch.full_like(last_improve, step),
                        last_improve)
                    age2 = step - reheat_start
                    in2 = (age2 >= 0) & (age2 < REHEAT_STEPS)
                    ph2 = age2.float() / REHEAT_STEPS
                    mult = torch.where(
                        in2,
                        1.0 + (REHEAT_FACTOR - 1.0) * torch.sin(np.pi * ph2),
                        mult)

            bc1, bc2 = 1 - B1, 1 - B2
            for p, m, v in ((ext, m_e, v_e), (intn, m_i, v_i)):
                g = p.grad
                m.mul_(B1).add_(g, alpha=bc1)
                v.mul_(B2).addcmul_(g, g, value=bc2)
                mhat = m / (1 - B1 ** (step + 1))
                vhat = v / (1 - B2 ** (step + 1))
                p.add_((mhat / (vhat.sqrt() + EPS)) * mult[:, None],
                       alpha=-lr)

            if with_noise:
                sched = 1.0
                if anneal:
                    # cosine from sigma0 to sigma0/10 over the whole run
                    sched = 0.1 + 0.9 * 0.5 * (
                        1.0 + np.cos(np.pi * step / max(TOTAL - 1, 1)))
                sig = torch.full((N,), sigma * sched, device=DEV,
                                 dtype=torch.float32) * mult
                apply_noise(ext, intn, sig)

        ext.grad = None
        intn.grad = None

        if (step + 1) % CHECKPOINT == 0 or step == TOTAL - 1:
            solved, mins = group_stats(best.cpu().numpy())
            per_ckpt.append(dict(step=step + 1, n_solved=solved,
                                 best=float(min(mins)), group_min=mins,
                                 t=time.time() - t0))
            write(complete=False)
            print(f"  step {step + 1:5d}: best {min(mins):8.2f} | "
                  f"solved {solved:3d}/{n_groups} | "
                  f"{time.time() - t0:5.1f}s", flush=True)

    write(complete=True)
    solved, mins = group_stats(best.cpu().numpy())
    print(f"RESULT {dataset} {arm} seed={seed} sig={sigma}: "
          f"{solved}/{n_groups} | best {min(mins):.2f} | "
          f"wall {time.time() - t0:.0f}s", flush=True)


if arm == "adam_cont":
    run(False, False, False)
elif arm == "adam_cont_reheat":
    run(False, False, True)
elif arm == "langevin_cont_static":
    run(True, False, False)
elif arm == "langevin_cont_anneal":
    run(True, True, False)
elif arm == "langevin_cont_anneal_reheat":
    run(True, True, True)
else:
    sys.exit(f"unknown arm {arm!r}")
