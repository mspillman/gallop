"""Run the Langevin probe matrix. Resumable per cell.

    .venv/bin/python tests/tools/repro/langevin_matrix.py [quick|full]

quick = 1 seed, 7 arms (~20 min). full = 3 seeds, same arms (~1 h).
Each cell is the same 10,000-gradient-evaluation budget as the PSO protocol:
20 cycles x 500 steps of 1000-particle groups, threshold chi2 < 100.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PY = sys.executable or ".venv/bin/python"
OUT = os.environ.get("LANG_OUTDIR", os.path.join(HERE, "langevin_results"))
os.makedirs(OUT, exist_ok=True)

stage = sys.argv[1] if len(sys.argv) > 1 else "quick"
if stage == "quick":
    seeds = [1234]
    sigmas = [0.005, 0.01, 0.02]
elif stage == "full":
    seeds = [1234, 2345, 3456]
    sigmas = [0.005, 0.01, 0.02, 0.05]
else:
    sys.exit("usage: langevin_matrix.py [quick|full]")

N, CYCLES, STEPS, THRESH = 10000, 20, 500, 100.0

# (arm, sigma) - sigma is ignored by the non-Langevin arms
ARMS = [("adam", 0.0), ("adam_reheat", 0.0),
        ("pso_q10", None), ("pso_orig", None)]
ARMS += [("langevin_static", s) for s in sigmas]
ARMS += [("langevin_anneal", 0.01), ("langevin_anneal_reheat", 0.01)]


def out_path(arm, sig, seed):
    if sig is None:
        fn = f"verap_{arm}_seed{seed}.json"
    else:
        fn = f"verap_{arm}_sig{sig}_seed{seed}.json"
    return os.path.join(OUT, fn)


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
        cmd = [PY, os.path.join(HERE, "langevin_probe.py"), arm, str(seed),
               str(0 if sig is None else sig), str(N), str(CYCLES),
               str(STEPS), str(THRESH)]
        print(f"\n=== [{time.strftime('%H:%M:%S')}] {arm} sigma={sig} "
              f"seed={seed} ===", flush=True)
        t0 = time.time()
        subprocess.run(cmd, cwd=REPO, check=True,
                       env={**os.environ, "LANG_OUTDIR": OUT})
        print(f"=== done in {time.time() - t0:.0f}s ===", flush=True)
        ran += 1

print(f"\nMATRIX COMPLETE stage={stage}: ran {ran}, skipped {skipped}, "
      f"elapsed {time.time() - t_all:.0f}s", flush=True)
