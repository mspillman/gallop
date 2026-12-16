"""Constant-LR control matrix. Resumable per cell.

    .venv/bin/python tests/tools/repro/langevin_constant_matrix.py [full|quick]

Holds the LR fixed for the whole 10,000-step run, so the only variable is the
noise/reheat schedule. This isolates noise annealing from the LR annealing that
`langevin_continuous.py` still has. Two LR values (1e-2, 3e-2) bracket the
cosine run's time-average.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PY = sys.executable or ".venv/bin/python"
OUT = os.environ.get("LANG_CONST_OUTDIR",
                     os.path.join(HERE, "langevin_constant_results"))
os.makedirs(OUT, exist_ok=True)

stage = sys.argv[1] if len(sys.argv) > 1 else "full"
seeds = [1234] if stage == "quick" else [1234, 2345, 3456]
N, TOTAL, THRESH = 10000, 10000, 100.0

# (arm, sigma, learning rate)
ARMS = [
    ("adam_const", 0.0, 0.01),
    ("adam_const", 0.0, 0.03),
    ("langevin_const_anneal", 0.01, 0.01),
    ("langevin_const_anneal", 0.01, 0.03),
    ("adam_const_reheat", 0.0, 0.01),
    ("langevin_const_anneal_reheat", 0.01, 0.01),
    ("langevin_const_static", 0.01, 0.01),
]


def out_path(arm, sig, lr, seed):
    return os.path.join(
        OUT, f"verap_{arm}_sig{sig}_lr{lr:g}_seed{seed}.json")


def complete(path):
    try:
        with open(path) as f:
            return bool(json.load(f).get("complete"))
    except Exception:
        return False


t_all = time.time()
ran = skipped = 0
for seed in seeds:
    for arm, sig, lr in ARMS:
        path = out_path(arm, sig, lr, seed)
        if complete(path):
            print(f"SKIP {os.path.basename(path)}", flush=True)
            skipped += 1
            continue
        print(f"\n=== [{time.strftime('%H:%M:%S')}] {arm} sigma={sig} "
              f"lr={lr:g} seed={seed} ===", flush=True)
        t0 = time.time()
        subprocess.run(
            [PY, os.path.join(HERE, "langevin_constant.py"), arm,
             str(seed), str(sig), str(N), str(TOTAL), str(THRESH)],
            cwd=REPO, check=True,
            env={**os.environ, "LANG_CONST_OUTDIR": OUT,
                 "LANG_LR": str(lr)})
        print(f"=== done in {time.time() - t0:.0f}s ===", flush=True)
        ran += 1

print(f"\nMATRIX COMPLETE stage={stage}: ran {ran}, skipped {skipped}, "
      f"elapsed {time.time() - t_all:.0f}s", flush=True)
