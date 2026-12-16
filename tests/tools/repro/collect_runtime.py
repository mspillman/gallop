"""Recollect the definitive runtime numbers.

Runs tests/tools/zmbench.py once per (dataset, config, stage) in a fresh
process, so no allocator state or compilation carries over between
measurements. zmbench itself does warmup + median of N event-timed calls.

    .venv/bin/python tests/tools/repro/collect_runtime.py [reps]
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
REPS = sys.argv[1] if len(sys.argv) > 1 else "15"
N = "10000"

ALL_STAGES = ["zm_fwd", "zm_fwd_bwd", "int_fwd", "int_fwd_bwd", "chi_fwd_bwd",
              "full_fwd_bwd"]
# config -> (triton chain, compile intensities, chi2 identity) -> stages to run
PLAN = {
    "original (all off)": (("0", "0", "0"), ALL_STAGES),
    "chain only        ": (("1", "0", "0"), ["zm_fwd", "zm_fwd_bwd", "full_fwd_bwd"]),
    "intensities only  ": (("0", "1", "0"), ["int_fwd", "int_fwd_bwd", "full_fwd_bwd"]),
    "chi2 identity only": (("0", "0", "1"), ["chi_fwd_bwd", "full_fwd_bwd"]),
    "all on (default)  ": (("1", "1", "1"), ALL_STAGES),
}


def run_one(dataset, stage, triton, comp, chi2id="0"):
    env = dict(os.environ, GALLOP_TRITON=triton,
               GALLOP_COMPILE_INTENSITIES=comp, GALLOP_CHISQD_IDENTITY=chi2id)
    out = subprocess.run(
        [sys.executable, os.path.join(os.path.dirname(HERE), "zmbench.py"), dataset, stage, N, REPS],
        capture_output=True, text=True, env=env, cwd=REPO).stdout
    med = re.search(r"serial \(median\) :\s*([\d.]+) ms", out)
    mn = re.search(r"\[min ([\d.]+),", out)
    launch = re.search(r"kernel launches : (\d+)", out)
    if not med:
        return None
    return (float(med.group(1)), float(mn.group(1)) if mn else float("nan"),
            int(launch.group(1)) if launch else -1)


for dataset, label in (("verap", "VERAPAMIL (SG 2, 33+1 atoms, 252 refl)"),
                       ("fam", "FAMOTIDINE (SG 14, 20 atoms, 228 refl)")):
    print(f"\n{'=' * 78}\n{label}   N={N}, median of {REPS} event-timed calls\n{'=' * 78}")
    print(f"{'stage':<15}{'config':<21}{'median':>9}{'min':>9}{'launches':>10}")
    for stage in ALL_STAGES:
        for cfg, ((tri, comp, chi2id), stages) in PLAN.items():
            if stage not in stages:
                continue
            r = run_one(dataset, stage, tri, comp, chi2id)
            if r is None:
                print(f"{stage:<15}{cfg:<21}{'FAILED':>9}")
                continue
            print(f"{stage:<15}{cfg:<21}{r[0]:>9.3f}{r[1]:>9.3f}{r[2]:>10}")
        print()
