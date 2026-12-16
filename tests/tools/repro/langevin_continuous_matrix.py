"""Run the continuous-budget Langevin matrix. Resumable per cell.

    .venv/bin/python tests/tools/repro/langevin_continuous_matrix.py [full|quick]

One continuous 10,000-step run per cell, one cosine LR schedule, no restarts.
quick = 1 seed; full = 3 seeds. 1000-particle groups, chi2 < 100.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PY = sys.executable or ".venv/bin/python"
OUT = os.environ.get("LANG_CONT_OUTDIR",
                     os.path.join(HERE, "langevin_continuous_results"))
os.makedirs(OUT, exist_ok=True)

stage = sys.argv[1] if len(sys.argv) > 1 else "full"
seeds = [1234] if stage == "quick" else [1234, 2345, 3456]
N, TOTAL, THRESH = 10000, 10000, 100.0

ARMS = [
    ("adam_cont", 0.0),
    ("adam_cont_reheat", 0.0),
    ("langevin_cont_static", 0.002),
    ("langevin_cont_static", 0.005),
    ("langevin_cont_static", 0.01),
    ("langevin_cont_anneal", 0.01),
    ("langevin_cont_anneal_reheat", 0.01),
]


def out_path(arm, sig, seed):
    return os.path.join(OUT, f"verap_{arm}_sig{sig}_seed{seed}.json")


def complete(path):
    try:
        with open(path) as f:
            return bool(json.load(f).get("complete"))
    except Exception:
        return False


t_all = time.time()
ran = skipped = 0
for seed in seeds:
    for arm, sig in ARMS:
        path = out_path(arm, sig, seed)
        if complete(path):
            print(f"SKIP {os.path.basename(path)}", flush=True)
            skipped += 1
            continue
        print(f"\n=== [{time.strftime('%H:%M:%S')}] {arm} sigma={sig} "
              f"seed={seed} ===", flush=True)
        t0 = time.time()
        subprocess.run(
            [PY, os.path.join(HERE, "langevin_continuous.py"), arm,
             str(seed), str(sig), str(N), str(TOTAL), str(THRESH)],
            cwd=REPO, check=True,
            env={**os.environ, "LANG_CONT_OUTDIR": OUT})
        print(f"=== done in {time.time() - t0:.0f}s ===", flush=True)
        ran += 1

print(f"\nMATRIX COMPLETE stage={stage}: ran {ran}, skipped {skipped}, "
      f"elapsed {time.time() - t_all:.0f}s", flush=True)
