"""Run the PSO comparison matrix: sorbitol first, then selexipag.

    .venv/bin/python tests/tools/pso_matrix.py [sorb|selex|all]

Each cell is 100 independent subswarms x 1000 particles (the historical GALLOP
protocol). Sorbitol uses 20 GALLOP iterations (easier structure); selexipag
uses 40 (historical median solution iteration is ~35).

The two arms are paired by seed: ASU does not change the initial positions, so
seed s gives the same 100 starting particles in both arms. Existing complete
cells are skipped, so the driver can simply be re-run after an interruption.

Both datasets (D-sorbitol and Selexipag) are local-only external datasets:
requested stages whose files are absent are skipped with an explicit message.
"""

from collections.abc import Iterator
from typing import Any
import json
import os
import subprocess
import sys
import time

from tool_data import case_available

# Legacy variant names accepted when looking for already-finished cells, so a
# rename does not force a re-run.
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUTDIR = os.environ.get("PSO_OUTDIR", os.path.join(HERE, "pso_bench_results"))
# Seeds are overridable so a run can be scoped to the available time budget.
# A paired comparison needs the same seeds in both arms; 3 seeds gives ~27
# events per arm at a ~9% solve rate (enough to detect ~+8 percentage points,
# directional only below that); 5 seeds is the comfortable default.
_DEFAULT_SEEDS = [1234, 2345, 3456, 4567, 5678]
SEEDS = [
    int(s) for s in os.environ.get("PSO_SEEDS", "").split(",") if s.strip()
] or _DEFAULT_SEEDS
# orig = pre-change swarm (sin/cos state, old flat +/-vmax clamp, no Haar, no
# ASU); new_q10 = current defaults (10%-period velocity clamp); new_q25 =
# previous defaults (quarter-period velocity clamp).
ARMS = [a for a in os.environ.get("PSO_ARMS", "").split(",") if a.strip()] or [
    "orig",
    "new_q10",
]
PROTOCOLS = {
    "sorb": dict(
        dataset="sorb", n_particles=100000, n_swarms=100, n_iters=20, thresh=100.0
    ),
    "selex": dict(
        dataset="selexipag", n_particles=100000, n_swarms=100, n_iters=40, thresh=100.0
    ),
}
PROTOCOL_FILES = {
    "sorb": (
        "src/gallop/example_data/100_d-sorbitol/GLUCIT03_refit.sdi",
        [
            f"src/gallop/example_data/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
            for i in (1, 2, 3)
        ],
    ),
    "selex": (
        "src/gallop/example_data/Selexipag/Selexipag.sdi",
        [
            "src/gallop/example_data/Selexipag/selexipag_1.zmatrix",
            "src/gallop/example_data/Selexipag/selexipag_2.zmatrix",
        ],
    ),
}


def out_path(p: dict[str, Any], arm: str, seed: int) -> str:
    """Return the result JSON path for one matrix cell."""
    return os.path.join(
        OUTDIR,
        f"{p['dataset']}_{arm}_n{p['n_particles']}_sw{p['n_swarms']}"
        f"_i{p['n_iters']}_seed{seed}.json",
    )


def is_complete(path: str) -> bool:
    """Return whether a result JSON exists and is complete."""
    try:
        with open(path) as f:
            return bool(json.load(f).get("complete"))
    except Exception:
        return False


def find_existing(p: dict[str, Any], arm: str, seed: int) -> str | None:
    """Canonical result path if complete, else any legacy-named equivalent."""
    path = out_path(p, arm, seed)
    if is_complete(path):
        return path
    legacy = [old for old, new in ALIASES.items() if new == arm]
    for old in legacy:
        alt = out_path(p, old, seed)
        if is_complete(alt):
            return alt
    return None


def cells(stages: list[str]) -> Iterator[tuple[str, dict[str, Any], str, int]]:
    """Yield dataset, protocol, arm and seed combinations for the selected stages."""
    for key in stages:
        p = PROTOCOLS[key]
        for seed in SEEDS:
            for arm in ARMS:
                yield key, p, arm, seed


stage = sys.argv[1] if len(sys.argv) > 1 else "all"
if stage not in ("sorb", "selex", "all"):
    sys.exit("usage: pso_matrix.py [sorb|selex|all]")
requested_stages = ["sorb", "selex"] if stage == "all" else [stage]
run_stages = []
for _stage in requested_stages:
    _sdi, _zms = PROTOCOL_FILES[_stage]
    if case_available(_sdi, _zms):
        run_stages.append(_stage)
    else:
        print(
            f"SKIP stage {_stage}: local-only external dataset is not present",
            flush=True,
        )
if not run_stages:
    raise SystemExit("No requested stages are available locally")
print(f"MATRIX stage={','.join(run_stages)} seeds={SEEDS} arms={ARMS}", flush=True)

t_all = time.time()
n_run = n_skip = 0
for key, p, arm, seed in cells(run_stages):
    existing = find_existing(p, arm, seed)
    if existing is not None:
        print(f"SKIP complete {os.path.basename(existing)}", flush=True)
        n_skip += 1
        continue
    cmd = [
        sys.executable,
        os.path.join(HERE, "pso_bench.py"),
        p["dataset"],
        arm,
        str(seed),
        str(p["n_particles"]),
        str(p["n_swarms"]),
        str(p["n_iters"]),
        str(p["thresh"]),
    ]
    print(
        f"\n=== [{time.strftime('%H:%M:%S')}] {key} {arm} seed={seed} "
        f"({p['n_swarms']}x{p['n_particles'] // p['n_swarms']}, "
        f"{p['n_iters']} it) ===",
        flush=True,
    )
    t0 = time.time()
    subprocess.run(cmd, cwd=REPO, check=True)
    print(f"=== done in {time.time() - t0:.0f} s ===", flush=True)
    n_run += 1

print(
    f"\nMATRIX COMPLETE stage={','.join(run_stages)}: ran {n_run}, skipped {n_skip}, "
    f"seeds={SEEDS}, elapsed {time.time() - t_all:.0f} s",
    flush=True,
)
