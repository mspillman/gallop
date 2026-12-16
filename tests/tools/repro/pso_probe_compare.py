"""Compare instrumented probe runs (pso_probe.py output).

    .venv/bin/python tests/tools/repro/pso_probe_compare.py <dataset> <seed> [variants...]
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
dataset = sys.argv[1] if len(sys.argv) > 1 else "selexipag"
seed = sys.argv[2] if len(sys.argv) > 2 else "1234"
variants = sys.argv[3:] or ["original", "pso_v015", "pso_v025", "pso_v050"]

rows = {}
for v in variants:
    p = os.path.join(HERE, "pso_bench_results", f"{dataset}_{v}_seed{seed}_probe.json")
    if not os.path.exists(p):
        continue
    rows[v] = json.load(open(p))["probe"]

if not rows:
    raise SystemExit("no probe files found")

for it in range(max(len(r) for r in rows.values())):
    print(f"\n{'='*100}\nGALLOP iteration {it}\n{'='*100}")
    print(f"{'variant':10s} {'entry med/best':>20s} {'exit med/best':>20s} "
          f"{'gain%':>6s} {'improved':>8s}")
    for v, rec in rows.items():
        if it >= len(rec):
            continue
        r = rec[it]
        gain = 100*(r['exit_median'] - r['entry_median'])/r['entry_median']
        print(f"{v:10s} {r['entry_median']:9.1f}/{r['entry_best']:9.1f} "
              f"{r['exit_median']:9.1f}/{r['exit_best']:9.1f} "
              f"{gain:6.1f} {r['frac_improved']:8.2f}")
    print(f"{'variant':10s} {'steps p50/p90 (tr tu, to rad, qu deg)':>50s} "
          f"{'clamp':>6s} {'|v|/lim p50':>11s}")
    for v, rec in rows.items():
        if it >= len(rec):
            continue
        r = rec[it]
        print(f"{v:10s} tr {r['trans_step_p50']:.3f}/{r['trans_step_p90']:.3f}  "
              f"to {r['tors_step_p50']:.2f}/{r['tors_step_p90']:.2f}  "
              f"qu {r['quat_step_p50_deg']:5.1f}/{r['quat_step_p90_deg']:5.1f}   "
              f"{r['clamp_frac']:6.2f} {r['v_over_p50']:11.2f}")
    print(f"{'variant':10s} {'near-antipodal tr/to/qu':>30s} {'flip tr/to':>12s}")
    for v, rec in rows.items():
        if it >= len(rec):
            continue
        r = rec[it]
        print(f"{v:10s} {r['near_antipodal_trans']:9.2f}/{r['near_antipodal_tors']:.2f}/"
              f"{r['near_antipodal_quat']:.2f} {r['pull_flip_rate_trans']:12.2f}/"
              f"{r['pull_flip_rate_tors']:.2f}")

print(f"\n{'='*100}\nsummary over iterations (best-of-run trajectory + mean clamp/step)\n{'='*100}")
for v, rec in rows.items():
    traj = " -> ".join(f"{r['exit_best']:.0f}" for r in rec)
    clamp = sum(r['clamp_frac'] for r in rec)/len(rec)
    tr = sum(r['trans_step_p50'] for r in rec)/len(rec)
    to = sum(r['tors_step_p50'] for r in rec)/len(rec)
    qu = sum(r['quat_step_p50_deg'] for r in rec)/len(rec)
    print(f"{v:10s} best: {traj}")
    print(f"{'':10s} mean clamp {clamp:.2f} | mean steps tr {tr:.3f} tu, "
          f"to {to:.2f} rad, qu {qu:.1f} deg")
