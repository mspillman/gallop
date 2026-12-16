"""Paired analysis of the PSO benchmark matrix.

    .venv/bin/python tests/tools/pso_analyse.py [dataset] [arm_a] [arm_b]

Defaults: all datasets, arm_a=orig (historical baseline: sin/cos state, old
clamp, no Haar, no ASU), arm_b=new_q10 (current defaults: angle-space state,
10%-period clamp, Haar init, ASU on). Legacy variant names are accepted.

The two arms are paired by seed: ASU does not change the initial positions, so
seed s gives the same 100 starting particles in both arms. The primary tests are
therefore paired:

  * McNemar (exact binomial on discordant subswarms) on solved-at-final-iter;
  * paired Wilcoxon on the per-seed mean solved-count curve (area under the
    cumulative solved curve), which uses every iteration, not just the last;
  * paired Wilcoxon on first-crossing iteration, censored at n_iters.

Censoring makes the last test approximate; it is reported as a descriptor, not
as the decision test.
"""

from typing import Any
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.environ.get("PSO_OUTDIR", os.path.join(HERE, "pso_bench_results"))

ALIASES = {
    "orig_asu_off": "orig",
    "original": "orig",
    "orig_asu_on": "orig_asu",
    "haar_asu_on": "haar_asu",
    "pso_v025": "new_q25",
    "v025_asu_on": "new_q25",
    "v025_asu_off": "new_q25_noasu",
    "pso_v050": "new_q50",
    "v050_asu_on": "new_q50",
    "pso_v015": "new_q15",
    "pso_v010": "new_q10",
}

DATASET_ALIASES = {"selex": "selexipag"}

dataset = sys.argv[1] if len(sys.argv) > 1 else "all"
dataset = DATASET_ALIASES.get(dataset, dataset)
arm_a = sys.argv[2] if len(sys.argv) > 2 else "orig"
arm_b = sys.argv[3] if len(sys.argv) > 3 else "new_q10"
arm_a = ALIASES.get(arm_a, arm_a)
arm_b = ALIASES.get(arm_b, arm_b)


def load() -> dict[tuple[str, str, int], dict[str, Any]]:
    """Load complete benchmark result cells."""
    runs = {}
    # include the fast-trig-0 archive so the published tables are reproducible
    paths = glob.glob(os.path.join(OUTDIR, "*.json"))
    paths += glob.glob(os.path.join(OUTDIR, "archive_fast_trig0", "*.json"))
    for path in paths:
        try:
            with open(path) as f:
                d = json.load(f)
        except Exception:
            continue
        if not d.get("complete"):
            continue
        if d.get("n_swarms") != 100 or d.get("n_particles") != 100000:
            continue
        variant = ALIASES.get(d["variant"], d["variant"])
        runs[(d["dataset"], variant, d["seed"])] = d
    return runs


def _is_haar(d: dict[str, Any]) -> bool:
    """HAAR=1 arms share a seeded initial draw (paired); HAAR=0 arms use an
    unseeded LHC (OS entropy) and are NOT paired with anything."""
    return d.get("provenance", {}).get("env", {}).get("GALLOP_PSO_HAAR", "1") != "0"


def _digest(d: dict[str, Any]) -> str | None:
    """Return the recorded initial-state digest."""
    return d.get("initial_state_digest")


def paired_test(a: np.ndarray, b: np.ndarray, name: str) -> float:
    """McNemar exact test on two equal-length boolean arrays."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5).pvalue
    print(
        f"  {name}: only {arm_a}={only_a}, only {arm_b}={only_b}, "
        f"McNemar exact p={p:.4g}"
    )
    return p


def unpaired_fisher(a: np.ndarray, b: np.ndarray, name: str) -> float:
    """Fisher exact on a 2x2 table of solved/unsolved for unpaired arms."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    tab = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
    r = fisher_exact(tab)
    print(
        f"  {name}: {a.sum()}/{len(a)} vs {b.sum()}/{len(b)}  "
        f"Fisher exact p={r.pvalue:.4g} (UNPAIRED)"
    )
    return r.pvalue


def mannwhitney(a: np.ndarray, b: np.ndarray, name: str) -> float | None:
    """Mann-Whitney U for unpaired continuous samples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or np.allclose(a, b):
        print(f"  {name}: insufficient variation (n={len(a)},{len(b)})")
        return None
    r = mannwhitneyu(a, b, alternative="two-sided")
    print(
        f"  {name}: Mann-Whitney U={r.statistic:.1f}, p={r.pvalue:.4g} "
        f"(UNPAIRED, n={len(a)},{len(b)})"
    )
    return r.pvalue


def wilcox(a: np.ndarray, b: np.ndarray, name: str) -> float | None:
    """Run a paired Wilcoxon signed-rank test for two arms."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a, b):
        print(f"  {name}: insufficient variation (n={len(a)})")
        return None
    try:
        r = wilcoxon(a, b, alternative="two-sided")
        print(
            f"  {name}: paired Wilcoxon W={r.statistic:.1f}, p={r.pvalue:.4g} "
            f"(n={len(a)} seeds)"
        )
        return r.pvalue
    except Exception as exc:
        print(f"  {name}: {type(exc).__name__}: {exc}")
        return None


runs = load()
datasets = sorted({k[0] for k in runs}) if dataset == "all" else [dataset]
if not datasets:
    sys.exit(f"no complete 100x1000 results in {OUTDIR}")

for ds in datasets:
    print(f"\n=== {ds} ===")
    seeds = sorted({k[2] for k in runs if k[0] == ds and k[1] in (arm_a, arm_b)})
    if not seeds:
        print("  no cells for the requested arms")
        continue
    rows = []
    missing = []
    for seed in seeds:
        da = runs.get((ds, arm_a, seed))
        db = runs.get((ds, arm_b, seed))
        if da is None or db is None:
            missing.append(seed)
            continue
        n = min(da["n_swarms"], db["n_swarms"])
        sa = [c < da["thresh"] for c in da["subswarm_chi2"][:n]]
        sb = [c < db["thresh"] for c in db["subswarm_chi2"][:n]]
        it = da["n_iters"]
        fsa = [it if x is None else x for x in da["first_solved_iter"][:n]]
        fsb = [it if x is None else x for x in db["first_solved_iter"][:n]]
        auc_a = float(np.mean([p["n_solved"] for p in da["per_iter"]]))
        auc_b = float(np.mean([p["n_solved"] for p in db["per_iter"]]))
        rows.append(
            dict(
                seed=seed,
                sa=sa,
                sb=sb,
                fsa=fsa,
                fsb=fsb,
                auc_a=auc_a,
                auc_b=auc_b,
                chis_a=np.array(da["subswarm_chi2"][:n]),
                chis_b=np.array(db["subswarm_chi2"][:n]),
                best_a=min(da["subswarm_chi2"]),
                best_b=min(db["subswarm_chi2"]),
                it=it,
                n=n,
            )
        )
        print(
            f"  seed {seed}: {arm_a} {sum(sa):3d}/{n}  "
            f"{arm_b} {sum(sb):3d}/{n}  | best "
            f"{min(da['subswarm_chi2']):8.2f} vs {min(db['subswarm_chi2']):8.2f}"
        )
    if missing:
        print(f"  INCOMPLETE seeds (skipped): {missing}")

    if not rows:
        continue
    n = rows[0]["n"]
    it = rows[0]["it"]
    sa = np.concatenate([r["sa"] for r in rows])
    sb = np.concatenate([r["sb"] for r in rows])
    fsa = np.concatenate([r["fsa"] for r in rows])
    fsb = np.concatenate([r["fsb"] for r in rows])
    print(
        f"  pooled: {arm_a} {sa.sum()}/{len(sa)} "
        f"({100 * sa.mean():.1f}%)  {arm_b} {sb.sum()}/{len(sb)} "
        f"({100 * sb.mean():.1f}%)"
    )
    solved_a = fsa[fsa < it]
    solved_b = fsb[fsb < it]
    print(
        f"  median first-crossing among solved: "
        f"{np.median(solved_a) if len(solved_a) else float('nan'):.1f} vs "
        f"{np.median(solved_b) if len(solved_b) else float('nan'):.1f} "
        f"(censored at {it}; n={len(solved_a)} vs {len(solved_b)})"
    )
    haar_a = all(
        _is_haar(runs[(ds, arm_a, sd)]) for sd in seeds if (ds, arm_a, sd) in runs
    )
    haar_b = all(
        _is_haar(runs[(ds, arm_b, sd)]) for sd in seeds if (ds, arm_b, sd) in runs
    )
    digs_a = {_digest(runs[(ds, arm_a, sd)]) for sd in seeds if (ds, arm_a, sd) in runs}
    digs_b = {_digest(runs[(ds, arm_b, sd)]) for sd in seeds if (ds, arm_b, sd) in runs}
    dig_ok = None in digs_a or None in digs_b or digs_a == digs_b
    paired = bool(haar_a and haar_b and dig_ok)
    print(
        f"  pairing: {'PAIRED' if paired else 'UNPAIRED'}"
        f" (haar {haar_a}/{haar_b}, digest {'match' if dig_ok else 'MISMATCH'})"
    )
    if paired:
        paired_test(sa, sb, "solved-at-final")
    else:
        unpaired_fisher(sa, sb, "solved-at-final")
    # Continuous metric: the threshold test throws away almost all of the
    # information, which matters for attributing a regression to one flag.
    # Subswarms are paired (identical initial particles per seed), so a paired
    # test over all of them is far more sensitive than the binary count; treat
    # it as a within-seed test and keep the seed-level curve test as primary.
    ca = np.concatenate([r["chis_a"] for r in rows])
    cb = np.concatenate([r["chis_b"] for r in rows])
    if paired:
        wilcox(ca, cb, "paired subswarm chi2 (all pairs)")
    else:
        mannwhitney(ca, cb, "subswarm chi2")
    for t in (150, 120, 100, 80, 60, 50):
        na, nb = int((ca < t).sum()), int((cb < t).sum())
        print(
            f"    chi2 < {t:<4} {arm_a} {na:3d}  {arm_b} {nb:3d}  (delta {nb - na:+d})"
        )
    if paired:
        wilcox(
            [r["auc_a"] for r in rows],
            [r["auc_b"] for r in rows],
            "mean solved-count curve",
        )
        wilcox(fsa, fsb, "first-crossing (censored)")
    else:
        mannwhitney(
            [r["auc_a"] for r in rows],
            [r["auc_b"] for r in rows],
            "mean solved-count curve",
        )
        mannwhitney(fsa, fsb, "first-crossing (censored)")

print(
    "\nNote: arms are paired by seed only when both use the seeded Haar "
    "init (HAAR=1) and initial-state digests match; otherwise tests are unpaired."
)
