#!/usr/bin/env python3
"""PSO convergence protocol (manual release gate).

Measures convergence non-regression between PSO flag configurations on the
repository-owned examples:

  * per-iteration global best chi² and subswarm counts below thresholds;
  * iterations-to-threshold (global best first crossing, and per-subswarm
    first crossing);
  * final best chi² and solved-subswarm count.

It is recorded evidence, never a CI-gated test. Runs are seeds × examples ×
arms; each cell is updated after every iteration and the driver resumes at cell
level (complete cells are skipped; partial cells are overwritten from the start).
Results are written to local-only, gitignored `tests/tools/pso_converge_results/`
by default (use `--outdir` for a curated location). The real protocol is 100
subswarms × 1000 particles (the historical GALLOP protocol): launch it with
enough time / GPU budget after the refactor gate. A tiny CPU smoke path is
provided for validating the tool itself (no timing claims):

    .venv/bin/python tests/tools/pso_converge.py --smoke

Real example (adjust arms/thresholds as needed):

    .venv/bin/python tests/tools/pso_converge.py \\
        --datasets verap,fam --arms orig,new_q10 --seeds 1234,2345,3456 \\
        --particles 100000 --swarms 100 --iterations 20 \\
        --solve-threshold 100 --thresholds 150,100,80

Datasets are repo-owned only (Verapamil SG 2, Famotidine SG 14). External
datasets (D-sorbitol, Ritonavir, Selexipag, CT-DMF2) are intentionally not
referenced by this tool: committed/recorded protocol runs must stay on
repo-owned data.

Each cell records the PSO_* environment, git SHA/code digest, device
and library versions, initial-state digest, and whether the arm is paired with
others (HAAR=0 uses an unseeded LHC, so orig/HAAR-off arms are unpaired with
HAAR-on arms for seed-matched comparisons).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from gallop.io.zmatrix import add_zmatrix

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_OUTDIR = HERE / "pso_converge_results"

# Like the other promoted tools, import the checkout under test (not whichever
# editable install the shared venv happens to point at).
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DATASETS = {
    "verap": (
        "Verapamil",
        "Verap.sdi",
        ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
    ),
    "fam": ("Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
}

# Mirrors the canonical arms in tests/tools/pso_bench.py (keep in sync; these
# are the configurations the convergence protocol compares, not the full
# historical variant table). Every flag is set explicitly, including PERM=0 for
# non-permutation arms, so an ambient environment cannot confound an arm. `vmax`
# is scaled for the current library clamp fraction (0.10) so qNN keeps its
# effective fraction of the wrap period.
_ORIG = {"PSO_WRAP": "0", "PSO_QUAT": "0"}
_NEW = {"PSO_WRAP": "1", "PSO_QUAT": "1"}
VARIANTS = {
    "orig": dict(
        env={
            **_ORIG,
            "PSO_HAAR": "0",
            "PSO_ASU": "0",
            "PSO_PERM": "0",
        },
        vmax=1.0,
    ),
    "new_q25": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "0",
        },
        vmax=2.5,
    ),
    "new_q15": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "0",
        },
        vmax=1.5,
    ),
    "new_q10": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "0",
        },
        vmax=1.0,
    ),
    "new_q05": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "0",
        },
        vmax=0.5,
    ),
    "new_q10_perm": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "1",
        },
        vmax=1.0,
    ),
    "new_q25_perm": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "1",
        },
        vmax=2.5,
    ),
    "new_q10_noasu": dict(
        env={
            **_NEW,
            "PSO_HAAR": "1",
            "PSO_ASU": "0",
            "PSO_PERM": "0",
        },
        vmax=1.0,
    ),
    "new_q10_nohaar": dict(
        env={
            **_NEW,
            "PSO_HAAR": "0",
            "PSO_ASU": "1",
            "PSO_PERM": "0",
        },
        vmax=1.0,
    ),
    "new_q10_noquat": dict(
        env={
            "PSO_WRAP": "1",
            "PSO_QUAT": "0",
            "PSO_HAAR": "1",
            "PSO_ASU": "1",
            "PSO_PERM": "0",
        },
        vmax=1.0,
    ),
    "new_q10_min": dict(
        env={
            "PSO_WRAP": "1",
            "PSO_QUAT": "0",
            "PSO_HAAR": "1",
            "PSO_ASU": "0",
            "PSO_PERM": "0",
        },
        vmax=1.0,
    ),
}

PSO_PROFILE = "0"


def _swarm_env() -> dict[str, str]:
    """Return the PSO flag environment recorded by convergence cells."""
    keys = (
        "PSO_WRAP",
        "PSO_QUAT",
        "PSO_HAAR",
        "PSO_ASU",
        "PSO_PERM",
        "PSO_PROFILE",
    )
    return {key: os.environ.get(key, "1") for key in keys}


def _git_sha() -> str | None:
    """Return the current git commit SHA."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _code_digest() -> str:
    """Return a short digest of files the result depends on."""
    h = hashlib.sha256()
    for rel in (
        "src/gallop/optim/swarm/coordinator.py",
        "src/gallop/optim/permutation.py",
        "src/gallop/core/backends/intensities_triton.py",
        "src/gallop/core/backends/intensities_triton_kernels.py",
        "src/gallop/core/chisqd.py",
        "src/gallop/core/chisqd_inputs/builder.py",
        "tests/tools/pso_converge.py",
    ):
        try:
            h.update((REPO / rel).read_bytes())
        except Exception:
            pass
    return h.hexdigest()[:16]


def _provenance() -> dict[str, Any]:
    """Return a dictionary of run environment and code provenance."""
    import torch

    try:
        triton_version = __import__("triton").__version__
    except Exception:
        triton_version = None
    import gallop

    return dict(
        env={
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(("GALLOP_", "PSO_"))
        },
        git_sha=_git_sha(),
        gallop_version=getattr(gallop, "__version__", None),
        torch_version=torch.__version__,
        triton_version=triton_version,
        device=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        platform=platform.platform(),
        python=platform.python_version(),
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        code_digest=_code_digest(),
    )


def _cell_path(
    outdir: Path,
    dataset: str,
    arm: str,
    seed: int,
    n_particles: int,
    n_swarms: int,
    n_iters: int,
) -> Path:
    """Return the result JSON path for one protocol cell."""
    return outdir / (
        f"{dataset}_{arm}_n{n_particles}_sw{n_swarms}_i{n_iters}_seed{seed}.json"
    )


def _first_crossing(values: list[float], threshold: float) -> int | None:
    """Return the first iteration below a threshold, or None."""
    for i, v in enumerate(values):
        if v < threshold:
            return i
    return None


def run_cell(args: argparse.Namespace) -> int:
    """Run one (dataset, arm, seed) cell in this process."""
    dataset = args.dataset
    arm = args.arm
    if dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    if arm not in VARIANTS:
        raise SystemExit(f"unknown arm {arm!r}; choose from {sorted(VARIANTS)}")

    cfg = VARIANTS[arm]
    for k, v in cfg["env"].items():
        os.environ[k] = v

    os.environ["PSO_PROFILE"] = PSO_PROFILE
    if args.smoke:
        # N >= the number of Verapamil reflections avoids the known small-N bug
        # in local.minimise (n_particles < n_reflections) while staying tiny.
        n_particles, n_swarms, n_iters = 256, 1, 1
        local_iters = 1
        device_name = "cpu"
        thresholds = [float(t) for t in ("150", "100", "80")]
        solve_threshold = 100.0
    else:
        n_particles = args.particles
        n_swarms = args.swarms
        n_iters = args.iterations
        local_iters = args.local_iters
        device_name = args.device
        thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
        solve_threshold = args.solve_threshold

    assert n_particles % n_swarms == 0, "n_particles must be divisible by n_swarms"
    subswarm = n_particles // n_swarms

    if device_name == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import numpy as np
    import torch

    from gallop.core.crystal import Crystal
    from gallop.optim import Swarm, local, seed_everything
    from gallop.optim.settings import Settings

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = _cell_path(
        outdir, dataset, arm, args.seed, n_particles, n_swarms, n_iters
    )

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    seed_everything(args.seed)
    t_start = time.time()
    name, sdi, zms = DATASETS[dataset]
    data_dir = REPO / "src" / "gallop" / "example_data"
    s = Crystal(name=name, ignore_H_atoms=True)
    s.add_data(str(data_dir / sdi), source="DASH")
    for z in zms:
        add_zmatrix(s, str(data_dir / z))
    s.get_total_degrees_of_freedom(verbose=False)

    pso_settings = Settings(
        pso_representation=(
            "angles" if os.environ.get("PSO_WRAP", "1") != "0" else "sincos"
        ),
        pso_quat_correct=os.environ.get("PSO_QUAT", "1") != "0",
        pso_haar_init=os.environ.get("PSO_HAAR", "1") != "0",
        pso_asu=os.environ.get("PSO_ASU", "1") != "0",
        pso_perm=os.environ.get("PSO_PERM", "0") != "0",
    )
    swarm = Swarm(
        s,
        settings=pso_settings,
        n_particles=n_particles,
        n_swarms=n_swarms,
        global_update=False,
        global_update_freq=100,
        inertia="ranked",
        inertia_bounds=(0.4, 0.9),
        c1=1.5,
        c2=1.5,
        limit_velocity=True,
        vmax=cfg["vmax"],
    )
    external, internal = swarm.get_initial_positions()
    initial_digest = hashlib.sha256(
        np.ascontiguousarray(external, dtype=np.float64).tobytes()
        + np.ascontiguousarray(internal, dtype=np.float64).tobytes()
    ).hexdigest()

    local_iterations = 500 if local_iters is None else int(local_iters)
    local_cooldown = min(100, max(1, local_iterations // 5))
    local_schedule = "constant" if local_iterations <= 5 else "1cycle"
    _local_settings = Settings(
        loss="xlogx",
        lr=0.05,
        n_LO_iters=local_iterations,
        n_cooldown=local_cooldown,
        learning_rate_schedule=local_schedule,
    )

    first_global: dict[str, int | None] = {str(t): None for t in thresholds}
    first_subswarm: dict[str, list[int | None]] = {
        str(t): [None] * n_swarms for t in thresholds
    }
    first_solved_solve_threshold: list[int | None] = [None] * n_swarms
    per_iter = []

    def _subswarm_chisqd() -> list[float]:
        """Return the current best chi-squared value per subswarm."""
        chi = swarm.best_chisqd
        return [
            float(chi[j * subswarm : (j + 1) * subswarm].min()) for j in range(n_swarms)
        ]

    def _payload(complete: bool) -> dict:
        """Build the result payload for the current cell state."""
        subs = _subswarm_chisqd()
        return dict(
            protocol="pso_converge",
            dataset=dataset,
            arm=arm,
            variant=arm,
            seed=args.seed,
            vmax=cfg["vmax"],
            flags={**{k: cfg["env"][k] for k in sorted(cfg["env"])}, **_swarm_env()},
            paired_by_seed=cfg["env"].get("PSO_HAAR") == "1",
            initial_state_digest=initial_digest,
            n_particles=n_particles,
            n_swarms=n_swarms,
            n_iters=n_iters,
            local_iters=local_iterations,
            device=str(device),
            solve_threshold=solve_threshold,
            thresholds=thresholds,
            complete=bool(complete),
            per_iter=per_iter,
            first_global_iter_below=first_global,
            first_subswarm_iter_below=first_subswarm,
            first_solved_iter=first_solved_solve_threshold,
            subswarm_chisqd=subs,
            n_solved=int(sum(c < solve_threshold for c in subs)),
            global_best=float(min(subs)),
            final_best_chisqd=float(min(subs)),
            wall_s=time.time() - t_start,
            smoke=bool(args.smoke),
            provenance=_provenance(),
        )

    def _write(complete: bool) -> None:
        """Atomically write the current result JSON."""
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_payload(complete), indent=1))
        os.replace(tmp, out_path)

    for i in range(n_iters):
        t0 = time.perf_counter()
        result = local.minimise(
            s,
            external=np.asarray(external),
            internal=np.asarray(internal),
            run=i,
            start_time=t_start,
            settings=_local_settings,
            n_reflections=len(s.hkl),
            check_min=100,
            save_CIF=False,
            use_progress_bar=False,
            verbose=False,
            profile=False,
            device=device,
        )
        t_min = time.perf_counter() - t0
        external, internal = swarm.update_position(result=result, verbose=False)
        subs = _subswarm_chisqd()
        global_best = min(subs)
        for t in thresholds:
            key = str(t)
            if first_global[key] is None and global_best < t:
                first_global[key] = i
            for j, c in enumerate(subs):
                if first_subswarm[key][j] is None and c < t:
                    first_subswarm[key][j] = i
        for j, c in enumerate(subs):
            if first_solved_solve_threshold[j] is None and c < solve_threshold:
                first_solved_solve_threshold[j] = i
        solved = int(sum(c < solve_threshold for c in subs))
        counts = {str(t): int(sum(c < t for c in subs)) for t in thresholds}
        per_iter.append(
            dict(
                iter=i,
                best_chisqd=global_best,
                n_solved=solved,
                counts_below=counts,
                t_minimise_s=t_min,
            )
        )
        _write(complete=False)
        print(
            f"  [{dataset} {arm} seed={args.seed}] iter {i}: best {global_best:9.2f}"
            f" | solved {solved:3d}/{n_swarms} | minimise {t_min:5.2f} s",
            flush=True,
        )

    _write(complete=True)
    final = _payload(True)
    print(
        f"RESULT {dataset} {arm} seed={args.seed}: solved "
        f"{final['n_solved']}/{n_swarms} | final best {final['final_best_chisqd']:.2f} | "
        f"first_global_iter_below={final['first_global_iter_below']} | "
        f"wall {final['wall_s']:.1f} s",
        flush=True,
    )
    return 0


def _parse_csv(text: str, valid: list[str] | None = None) -> list[str]:
    """Parse a comma-separated CLI option list."""
    items = [x.strip() for x in text.split(",") if x.strip()]
    if valid is not None:
        bad = [x for x in items if x not in valid]
        if bad:
            raise SystemExit(f"unknown value(s) {bad}; choose from {valid}")
    return items


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and run the convergence protocol driver or one cell."""
    parser = argparse.ArgumentParser(
        description="PSO convergence protocol driver/cell."
    )
    parser.add_argument(
        "--datasets",
        default="verap,fam",
        help="comma-separated: verap,fam (repo-owned examples only)",
    )
    parser.add_argument(
        "--arms",
        default="orig,new_q10",
        help=f"comma-separated variants: {','.join(sorted(VARIANTS))}",
    )
    parser.add_argument("--seeds", default="1234,2345,3456")
    parser.add_argument("--particles", type=int, default=100000)
    parser.add_argument("--swarms", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--solve-threshold", type=float, default=100.0)
    parser.add_argument("--thresholds", default="150,100,80")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run cells even if a complete result exists",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--local-iters",
        type=int,
        default=None,
        help="override minimiser n_iterations (default: settings default 500)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny CPU smoke run (verap, orig+new_q10, 256 particles, 1 swarm, 1 iter)",
    )
    parser.add_argument("--cell", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--arm", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.cell:
        if not args.dataset or not args.arm or args.seed is None:
            raise SystemExit("--cell requires --dataset, --arm and --seed")
        return run_cell(args)

    if args.smoke:
        datasets = ["verap"]
        arms = ["orig", "new_q10"]
        seeds = [1234]
        outdir = Path(args.outdir)
        if args.outdir == str(DEFAULT_OUTDIR):
            outdir = HERE / "pso_converge_smoke_results"
        particles, swarms, iterations = 256, 1, 1
    else:
        datasets = _parse_csv(args.datasets, sorted(DATASETS))
        arms = _parse_csv(args.arms, sorted(VARIANTS))
        seeds = [int(x) for x in _parse_csv(args.seeds)]
        outdir = Path(args.outdir)
        particles, swarms, iterations = args.particles, args.swarms, args.iterations

    outdir.mkdir(parents=True, exist_ok=True)
    ran = skipped = 0
    t_all = time.time()
    for dataset in datasets:
        for arm in arms:
            for seed in seeds:
                path = _cell_path(
                    outdir, dataset, arm, seed, particles, swarms, iterations
                )
                if path.exists() and not args.force and not args.smoke:
                    try:
                        if json.loads(path.read_text()).get("complete"):
                            print(f"SKIP complete {path.name}", flush=True)
                            skipped += 1
                            continue
                    except Exception:
                        pass
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--cell",
                    "--dataset",
                    dataset,
                    "--arm",
                    arm,
                    "--seed",
                    str(seed),
                    "--particles",
                    str(particles),
                    "--swarms",
                    str(swarms),
                    "--iterations",
                    str(iterations),
                    "--outdir",
                    str(outdir),
                    "--solve-threshold",
                    str(args.solve_threshold),
                    "--thresholds",
                    args.thresholds,
                    "--device",
                    "cpu" if args.smoke else args.device,
                ]
                if args.local_iters is not None:
                    cmd += ["--local-iters", str(args.local_iters)]
                if args.smoke:
                    cmd += ["--smoke"]
                print(
                    f"\n=== {dataset} {arm} seed={seed} "
                    f"({swarms}x{particles // swarms}, {iterations} it) ===",
                    flush=True,
                )
                subprocess.run(cmd, cwd=REPO, check=True)
                ran += 1
    print(
        f"\nPSO_CONVERGE COMPLETE: ran {ran}, skipped {skipped}, "
        f"elapsed {time.time() - t_all:.1f} s, outdir {outdir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
