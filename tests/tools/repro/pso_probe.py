"""Instrumented outer-loop probe: why do the wrapped-PSO options underperform
on selexipag?

Replicates Swarm.update_position (identical logic, instrumented) and, per
GALLOP iteration, records:

  entry_chi2   - chi2 evaluated at the proposed starting points BEFORE the
                 local run (the quality of what the swarm hands the optimiser)
  exit_chi2    - chi2 after the local run
  steps        - physical displacement per DoF type between the previous exit
                 and the new proposed start (turns / radians / degrees), i.e.
                 the actual swarm step-size distribution
  clamp        - fraction of velocity columns pinned at the clamp, and |v|/limit
  antipodal    - fraction of DoFs near-antipodal to the swarm's best particle,
                 plus the pull sign-flip rate there (wrap-difference oscillation)

    .venv/bin/python tests/tools/repro/pso_probe.py <dataset> <variant> <seed> \
        [n_particles] [n_swarms] [n_iters]
"""
import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

dataset, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
N_PARTICLES = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
N_SWARMS = int(sys.argv[5]) if len(sys.argv) > 5 else 20
N_ITERS = int(sys.argv[6]) if len(sys.argv) > 6 else 10

VARIANTS = {
    "original": dict(env={"GALLOP_PSO_WRAP": "0", "GALLOP_PSO_QUAT": "0",
                          "GALLOP_PSO_HAAR": "0"}, vmax=1.0),
    "pso_v025": dict(env={"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "1",
                          "GALLOP_PSO_HAAR": "1"}, vmax=1.0),
    "pso_v050": dict(env={"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "1",
                          "GALLOP_PSO_HAAR": "1"}, vmax=2.0),
}
cfg = VARIANTS[variant]
for k, v in cfg["env"].items():
    os.environ[k] = v

import torch
from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd
from gallop.optim import Swarm, local, seed_everything

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                    "gallop", "example_data")
DATASETS = {
    "verap": ("Verapamil", "Verap.sdi",
              ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]),
    "selexipag": ("Selexipag", "Selexipag/Selexipag.sdi",
                  ["Selexipag/selexipag_1.zmatrix", "Selexipag/selexipag_2.zmatrix"]),
}
name, sdi, zms = DATASETS[dataset]

seed_everything(seed)
t_start = time.time()
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    s.add_zmatrix(f"{DATA}/{z}")
s.get_total_degrees_of_freedom(verbose=False)
n_pos = s.total_position_degrees_of_freedom
n_rot = s.total_rotation_degrees_of_freedom
n_tors = s.total_internal_degrees_of_freedom
n_frag = n_rot // 4

swarm = Swarm(s, n_particles=N_PARTICLES, n_swarms=N_SWARMS,
              global_update=False, global_update_freq=100,
              inertia="ranked", inertia_bounds=(0.4, 0.9),
              c1=1.5, c2=1.5, limit_velocity=True, vmax=cfg["vmax"])
settings = local.get_minimiser_settings(s)
settings.update(dict(save_CIF=False, use_progress_bar=False, verbose=False))

wrap_mode = os.environ.get("GALLOP_PSO_WRAP", "1") != "0"
col_period, quat_slices = swarm._swarm_layout()
if col_period is None:                       # original (sin/cos) layout
    col_period = np.zeros(2*n_pos + n_rot + 2*n_tors)
limit = np.where(col_period > 0, cfg["vmax"]*col_period*0.25, 0.5*cfg["vmax"]) \
    if wrap_mode else np.full(2*n_pos + n_rot + 2*n_tors, cfg["vmax"])


def entry_chi2(external, internal):
    """Forward-only chi2 at the proposed starting points."""
    t = chisqd_inputs.get_all_required_tensors(
        s, external=np.asarray(external), internal=np.asarray(internal),
        requires_grad=False, verbose=False)
    with torch.no_grad():
        c = chisqd.get_chisqd(zm=t["zm"], int_tensors=t["int_tensors"],
                           chisqd_tensors=t["chisqd_tensors"])
    out = c.detach().cpu().numpy().reshape(-1)
    del t
    return out


def wrapd(d, period):
    return d - period*np.round(d/period)


def separations(ext_a, int_a, ext_b, int_b):
    """Physical angular separation per DoF type, a vs b (broadcast b)."""
    d_tr = np.abs(wrapd(ext_a[:, :n_pos] - ext_b[:, :n_pos], 1.0))
    d_to = np.abs(wrapd(int_a - int_b, 2*np.pi))
    d_qu = []
    for i in range(n_frag):
        qa = ext_a[:, n_pos+4*i:n_pos+4*i+4]
        qb = ext_b[:, n_pos+4*i:n_pos+4*i+4]
        qa = qa/np.linalg.norm(qa, axis=1, keepdims=True)
        qb = qb/np.linalg.norm(qb, axis=1, keepdims=True)
        dot = np.clip(np.abs((qa*qb).sum(axis=1)), 0.0, 1.0)
        d_qu.append(2*np.arccos(dot))
    return d_tr, d_to, np.stack(d_qu, axis=1) if d_qu else np.zeros((ext_a.shape[0], 0))


def pct(a, p):
    return float(np.percentile(a, p)) if a.size else 0.0


probe = []
external, internal = swarm.get_initial_positions()
external, internal = np.asarray(external), np.asarray(internal)
prev_exit = (external.copy(), internal.copy())
prev_sign = None

for i in range(N_ITERS):
    # ---- entry chi2 of the proposed starts (before the local run) ----------
    t0 = time.perf_counter()
    c_entry = entry_chi2(external, internal)
    t_entry = time.perf_counter() - t0

    # ---- local optimisation (the real thing) ------------------------------
    t0 = time.perf_counter()
    result = local.minimise(s, external=external, internal=internal,
                            run=i, start_time=t_start, **settings)
    t_min = time.perf_counter() - t0
    exit_ext = np.asarray(result["external"])
    exit_int = np.asarray(result["internal"])
    c_exit = np.asarray(result["chi_2"]).reshape(-1)

    # ---- replicate Swarm.update_position, instrumented --------------------
    swarm.position = swarm.get_position_from_dof(exit_ext, exit_int)
    if swarm.particle_best_position is None:
        swarm.particle_best_position = np.copy(swarm.position)
        swarm.best_chi_2 = np.copy(c_exit)
    if swarm.velocity is None:
        swarm.velocity = np.zeros_like(swarm.position)
    swarm.update_best(c_exit)
    swarm.get_new_velocities(global_update=False, verbose=False)

    v = swarm.velocity
    clamp_frac = float((np.abs(v) >= 0.999*limit.reshape(1, -1)).mean())
    v_over = np.abs(v)/limit.reshape(1, -1)
    swarm.position = swarm.position + swarm.velocity
    new_ext, new_int = swarm.get_new_external_internal(swarm.position)
    new_ext, new_int = np.asarray(new_ext), np.asarray(new_int)

    # ---- physical displacement: previous exit -> new proposed start -------
    d_tr, d_to, d_qu = separations(new_ext, new_int, prev_exit[0], prev_exit[1])

    # ---- near-antipodal fraction and pull sign-flip rate vs swarm best ----
    gidx = int(np.argmin(swarm.best_chi_2))
    g_ext, g_int = swarm.get_new_external_internal(
        swarm.particle_best_position[gidx:gidx+1])
    s_tr, s_to, s_qu = separations(new_ext, new_int, np.asarray(g_ext),
                                   np.asarray(g_int))
    near_tr = float((s_tr > 0.45).mean())
    near_to = float((s_to > 0.45*2*np.pi).mean())
    near_qu = float((s_qu > 0.45*np.pi).mean()) if s_qu.size else 0.0
    sign_tr = np.sign(wrapd(new_ext[:, :n_pos] - np.asarray(g_ext)[:, :n_pos], 1.0))
    sign_to = np.sign(wrapd(new_int - np.asarray(g_int), 2*np.pi))
    if prev_sign is not None:
        band_tr = s_tr > 0.45
        band_to = s_to > 0.45*2*np.pi
        flip_tr = float((sign_tr[band_tr] != prev_sign[0][band_tr]).mean()) \
            if band_tr.any() else 0.0
        flip_to = float((sign_to[band_to] != prev_sign[1][band_to]).mean()) \
            if band_to.any() else 0.0
    else:
        flip_tr = flip_to = 0.0
    prev_sign = (sign_tr, sign_to)

    rec = dict(
        iter=i,
        entry_best=float(c_entry.min()), entry_median=float(np.median(c_entry)),
        exit_best=float(c_exit.min()), exit_median=float(np.median(c_exit)),
        exit_best_prev_iter=float(swarm.best_chi_2.min()),
        gain_median=float(np.median(c_entry) - np.median(c_exit)),
        frac_improved=float((c_exit < c_entry).mean()),
        clamp_frac=clamp_frac, v_over_p50=pct(v_over, 50), v_over_p99=pct(v_over, 99),
        trans_step_p50=pct(d_tr, 50), trans_step_p90=pct(d_tr, 90),
        tors_step_p50=pct(d_to, 50), tors_step_p90=pct(d_to, 90),
        quat_step_p50_deg=float(np.degrees(pct(d_qu, 50))),
        quat_step_p90_deg=float(np.degrees(pct(d_qu, 90))),
        near_antipodal_trans=near_tr, near_antipodal_tors=near_to,
        near_antipodal_quat=near_qu,
        pull_flip_rate_trans=flip_tr, pull_flip_rate_tors=flip_to,
        t_entry_s=t_entry, t_minimise_s=t_min,
    )
    probe.append(rec)
    print(f"  iter {i}: entry {rec['entry_median']:8.1f}/{rec['entry_best']:8.1f} "
          f"-> exit {rec['exit_median']:8.1f}/{rec['exit_best']:8.1f} "
          f"| step p50 tr {rec['trans_step_p50']:.3f} tu to {rec['tors_step_p50']:.2f} rad "
          f"qu {rec['quat_step_p50_deg']:5.1f} deg "
          f"| clamp {clamp_frac:5.2f} | near-antip {near_tr:.2f}/{near_to:.2f}/{near_qu:.2f} "
          f"| flip {flip_tr:.2f}/{flip_to:.2f}", flush=True)

    prev_exit = (exit_ext.copy(), exit_int.copy())
    external, internal = new_ext, new_int

outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "pso_bench_results")
os.makedirs(outdir, exist_ok=True)
path = os.path.join(outdir, f"{dataset}_{variant}_seed{seed}_probe.json")
with open(path, "w") as f:
    json.dump(dict(dataset=dataset, variant=variant, seed=seed, vmax=cfg["vmax"],
                   n_particles=N_PARTICLES, n_swarms=N_SWARMS, probe=probe,
                   wall_s=time.time() - t_start), f, indent=1)
print(f"PROBE {dataset} {variant} seed={seed} written to {path}", flush=True)
