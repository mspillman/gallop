"""PSO variant benchmark: count subswarm solutions after N GALLOP iterations.

    .venv/bin/python tests/tools/pso_bench.py <dataset> <variant> <seed> \
        [n_particles] [n_swarms] [n_GALLOP_iters] [chi2_solution_threshold]

A *subswarm* is one independent PSO swarm of n_particles/n_swarms particles.
The historical GALLOP protocol is 100 swarms x 1000 particles: with the
arguments above that is n_particles=100000, n_swarms=100. The historical
baseline (original GALLOP, no PSO changes) is the `orig` variant.

Variant names are `<representation>_q<NN>[_<asu>]`, where qNN is the velocity
clamp as a FRACTION OF THE WRAP PERIOD per iteration (not the vmax argument):
q25 = quarter period (0.25 turns / pi/2 rad / 0.5 per quaternion component),
q50 = half period, q15, q10. The q-names apply to the angle-space
representation only; the original sin/cos representation uses the old flat
+/-vmax clamp and has no period-fraction name.

Variants (every flag is set explicitly - nothing is inherited from the shell).
`vmax` values are pinned relative to the library clamp fraction
(`PSO_CLAMP_FRACTION=0.10`) so qNN keeps its effective fraction of the wrap
period; the old flat-clamp arms keep `vmax=1.0`:
  orig           : WRAP=0 QUAT=0 HAAR=0 ASU=0   old clamp  (pre-change swarm)
  orig_asu       : WRAP=0 QUAT=0 HAAR=0 ASU=1   old clamp
  haar           : WRAP=0 QUAT=0 HAAR=1 ASU=0   old clamp
  haar_asu       : WRAP=0 QUAT=0 HAAR=1 ASU=1   old clamp
  new_q10        : WRAP=1 QUAT=1 HAAR=1 ASU=1   q10  (current defaults)
  new_q25        : WRAP=1 QUAT=1 HAAR=1 ASU=1   q25  (previous defaults)
  new_q50        : WRAP=1 QUAT=1 HAAR=1 ASU=1   q50  (0.5 turn / pi)
  new_q15        : WRAP=1 QUAT=1 HAAR=1 ASU=1   q15
  new_q75        : WRAP=1 QUAT=1 HAAR=1 ASU=1   q75  (0.75 turn / 1.5pi)
  new_q100       : WRAP=1 QUAT=1 HAAR=1 ASU=1   q100 (= no clamping)
  new_q05        : WRAP=1 QUAT=1 HAAR=1 ASU=1   q05  (0.05 turn / 0.1pi)
  new_q10_perm   : new_q10 + GALLOP_PSO_PERM=1  (S_k assignment)
  new_q25_perm   : new_q25 + GALLOP_PSO_PERM=1

Leave-one-out from the new bundle (for attributing a regression to one flag):
  new_q10_noasu  : WRAP=1 QUAT=1 HAAR=1 ASU=0   q10
  new_q10_nohaar : WRAP=1 QUAT=1 HAAR=0 ASU=1   q10
  new_q10_noquat : WRAP=1 QUAT=0 HAAR=1 ASU=1   q10
  new_q10_min    : WRAP=1 QUAT=0 HAAR=1 ASU=0   q10
  wrap_q10       : WRAP=1 QUAT=0 HAAR=0 ASU=0   q10 (unpaired: HAAR=0)
  new_q25_noasu  : WRAP=1 QUAT=1 HAAR=1 ASU=0   q25
  new_q25_nohaar : WRAP=1 QUAT=1 HAAR=0 ASU=1   q25
  new_q25_noquat : WRAP=1 QUAT=0 HAAR=1 ASU=1   q25
  new_q25_nowrap : WRAP=0 QUAT=1 HAAR=1 ASU=1   old clamp (WRAP off)

Legacy names (original, pso_v025, v025_asu_on, v050_asu_on, ...) are accepted
as aliases and resolve to the same configuration; the alias used is recorded in
`variant_legacy` in the JSON.

A subswarm counts as solved if its best chi2 after the final iteration is
below the threshold. Per-subswarm first-crossing iterations are recorded, so
the result can be analysed as survival data rather than only as a binary
outcome at the final iteration.

Results are written to tests/tools/pso_bench_results/ (override with
PSO_OUTDIR) as <dataset>_<variant>_n<n>_sw<n>_i<n>_seed<seed>.json, and are
rewritten after every iteration with "complete": false so a long run is not
lost. The file also records the full GALLOP_* environment, git SHA and library
versions.
"""
from typing import Any
import os
import sys
import json
import time
import hashlib
import platform
import subprocess

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from tool_data import case_available

dataset, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
N_PARTICLES = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
N_SWARMS = int(sys.argv[5]) if len(sys.argv) > 5 else 20
N_ITERS = int(sys.argv[6]) if len(sys.argv) > 6 else 10
THRESH = float(sys.argv[7]) if len(sys.argv) > 7 else 100.0

_ORIG = {"GALLOP_PSO_WRAP": "0", "GALLOP_PSO_QUAT": "0",
         "GALLOP_PSO_PERM": "0"}
_NEW = {"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "1",
        "GALLOP_PSO_PERM": "0"}

VARIANTS = {
    "orig":          dict(env={**_ORIG, "GALLOP_PSO_HAAR": "0",
                               "GALLOP_PSO_ASU": "0"}, vmax=1.0),
    "orig_asu":      dict(env={**_ORIG, "GALLOP_PSO_HAAR": "0",
                               "GALLOP_PSO_ASU": "1"}, vmax=1.0),
    "haar":          dict(env={**_ORIG, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "0"}, vmax=1.0),
    "haar_asu":      dict(env={**_ORIG, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=1.0),
    "new_q25":       dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=2.5),
    "new_q25_noasu": dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "0"}, vmax=2.5),
    "new_q50":       dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=5.0),
    "new_q15":       dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=1.5),
    "new_q10":       dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=1.0),
    # larger allowed steps. limit = vmax * period * PSO_CLAMP_FRACTION, so
    # vmax 5/7.5/10 give 0.5/0.75/1.0 turn for translations and pi, 1.5pi,
    # 2pi for torsions at the current 0.10 fraction.
    # new_q100 is effectively NO clamping: a full-cell translation step, a full
    # turn of torsion, and quaternion components bounded only by |q| <= 1.
    "new_q75":       dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=7.5),
    "new_q100":      dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=10.0),
    # tighter than the original effective clamp (below the 0.10-turn setting)
    "new_q05":       dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1"}, vmax=0.5),
    # permutation (S_k) arms: identical-copy assignment on top of the bundle
    "new_q10_perm":  dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1",
                               "GALLOP_PSO_PERM": "1"}, vmax=1.0),
    "new_q25_perm":  dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                               "GALLOP_PSO_ASU": "1",
                               "GALLOP_PSO_PERM": "1"}, vmax=2.5),
    # leave-one-out from the new-defaults bundle: attributes a regression to a
    # single flag instead of the bundle. `new_q25` minus one.
    "new_q25_nohaar": dict(env={**_NEW, "GALLOP_PSO_HAAR": "0",
                                "GALLOP_PSO_ASU": "1"}, vmax=2.5),
    "new_q25_noquat": dict(env={"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "0",
                                "GALLOP_PSO_HAAR": "1",
                                "GALLOP_PSO_ASU": "1",
                                "GALLOP_PSO_PERM": "0"}, vmax=2.5),
    "new_q25_nowrap": dict(env={"GALLOP_PSO_WRAP": "0", "GALLOP_PSO_QUAT": "1",
                                "GALLOP_PSO_HAAR": "1",
                                "GALLOP_PSO_ASU": "1",
                                "GALLOP_PSO_PERM": "0"}, vmax=1.0),
    # clamp axis at the bundle, for the "quarter turn is too loose" question
    "new_q10_noasu":  dict(env={**_NEW, "GALLOP_PSO_HAAR": "1",
                                "GALLOP_PSO_ASU": "0"}, vmax=1.0),
    "new_q10_nohaar": dict(env={**_NEW, "GALLOP_PSO_HAAR": "0",
                                "GALLOP_PSO_ASU": "1"}, vmax=1.0),
    "new_q10_noquat": dict(env={"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "0",
                                "GALLOP_PSO_HAAR": "1",
                                "GALLOP_PSO_ASU": "1",
                                "GALLOP_PSO_PERM": "0"}, vmax=1.0),
    # minimal angle-space candidate at the winning clamp: WRAP only, no Haar.
    # NB HAAR=0 means an unseeded LHC, so this arm is NOT paired with any
    # HAAR=1 arm - analyse it unpaired.
    "wrap_q10":       dict(env={"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "0",
                                "GALLOP_PSO_HAAR": "0",
                                "GALLOP_PSO_ASU": "0",
                                "GALLOP_PSO_PERM": "0"}, vmax=1.0),
    # WRAP + seeded Haar, no QUAT/ASU: the paired minimal-candidate comparison
    "new_q10_min":    dict(env={"GALLOP_PSO_WRAP": "1", "GALLOP_PSO_QUAT": "0",
                                "GALLOP_PSO_HAAR": "1",
                                "GALLOP_PSO_ASU": "0",
                                "GALLOP_PSO_PERM": "0"}, vmax=1.0),
}

# Legacy names -> canonical. Kept so old commands and old result files resolve.
ALIASES = {
    "orig_asu_off": "orig",
    "original":     "orig",
    "orig_asu_on":  "orig_asu",
    "haar_asu_on":  "haar_asu",
    "pso_v025":     "new_q25",
    "v025_asu_on":  "new_q25",
    "v025_asu_off": "new_q25_noasu",
    "pso_v050":     "new_q50",
    "v050_asu_on":  "new_q50",
    "pso_v015":     "new_q15",
    "pso_v010":     "new_q10",
}

variant_legacy = variant if variant in ALIASES else None
if variant in ALIASES:
    print(f"[pso_bench] variant {variant!r} is a legacy alias for "
          f"{ALIASES[variant]!r}", flush=True)
    variant = ALIASES[variant]
if variant not in VARIANTS:
    sys.exit(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
cfg = VARIANTS[variant]
for k, v in cfg["env"].items():
    os.environ[k] = v
# Pin the performance flags so a PSO comparison cannot be confounded by an
# ambient environment. The fused paths are numerically equivalent to the
# reference paths; this only makes the recorded environment self-describing.
# FAST_TRIG is the exception: it is a sanctioned approximation, but it is
# equivalent to the reference within the documented tolerance gates, and both
# arms of a matrix run with the same setting, so the comparison is unaffected.
for k, v in (("GALLOP_TRITON", "1"),
             ("GALLOP_TRITON_INTENSITIES", "1"),
             ("GALLOP_CHISQD_IDENTITY", "1"),
             ("GALLOP_COMPILE_INTENSITIES", "1"),
             ("GALLOP_TRITON_FAST_TRIG", "1")):
    os.environ[k] = v

from gallop.core.crystal import Crystal
from gallop.optim import Swarm, local, seed_everything

import torch
import gallop

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "src", "gallop", "example_data")
DATASETS = {
    "verap": ("Verapamil", "Verap.sdi",
              ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]),
    "selexipag": ("Selexipag", "Selexipag/Selexipag.sdi",
                  ["Selexipag/selexipag_1.zmatrix", "Selexipag/selexipag_2.zmatrix"]),
    "fam": ("Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
    "sorb": ("Sorbitol", "100_d-sorbitol/GLUCIT03_refit.sdi",
             [f"100_d-sorbitol/GLUCIT03_{i}.zmatrix" for i in (1, 2, 3)]),
    "riton": ("Ritonavir", "6_Ritonavir/ritonavir_refit.sdi",
              ["6_Ritonavir/YIGPIO01_1.zmatrix"]),
}
name, sdi, zms = DATASETS[dataset]
if not case_available(f"src/gallop/example_data/{sdi}",
                      [f"src/gallop/example_data/{z}" for z in zms]):
    raise SystemExit(
        f"SKIPPED: dataset {dataset!r} requires a local-only external dataset copy")


def _git_sha() -> str | None:
    """Return the current git commit SHA."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _code_digest() -> str:
    """sha256 over the files whose state the result depends on.

    The working tree can change without a new commit, so git_sha alone cannot
    distinguish two code states. This can.
    """
    import hashlib as _h
    h = _h.sha256()
    for rel in ("src/gallop/optim/swarm.py", "src/gallop/optim/permutation.py",
                "src/gallop/core/backends/intensities_triton.py", "src/gallop/core/chisqd.py",
                "src/gallop/core/chisqd_inputs.py", "tests/tools/pso_bench.py"):
        try:
            with open(os.path.join(REPO, rel), "rb") as f:
                h.update(f.read())
        except Exception:
            pass
    return h.hexdigest()[:16]


def _provenance() -> dict[str, Any]:
    """Return a dictionary of run environment and code provenance."""
    try:
        triton_version = __import__("triton").__version__
    except Exception:
        triton_version = None
    return dict(
        env={k: v for k, v in sorted(os.environ.items())
             if k.startswith("GALLOP_")},
        git_sha=_git_sha(),
        gallop_version=getattr(gallop, "__version__", None),
        torch_version=torch.__version__,
        triton_version=triton_version,
        device=(torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else "cpu"),
        platform=platform.platform(),
        python=platform.python_version(),
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        code_digest=_code_digest(),
    )


PROV = _provenance()
OUTDIR = os.environ.get("PSO_OUTDIR", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "pso_bench_results"))
os.makedirs(OUTDIR, exist_ok=True)
_PROFILE = os.environ.get("GALLOP_PROFILE", "0") != "0"
_IDENTITY = os.environ.get("GALLOP_PROFILE_IDENTITY", "1") != "0"
_TAG = ("_prof" if _PROFILE else "") + (
    ("_id0" if not _IDENTITY else "") if _PROFILE else "")
OUT = os.path.join(
    OUTDIR,
    f"{dataset}_{variant}{_TAG}_n{N_PARTICLES}_sw{N_SWARMS}_i{N_ITERS}_seed{seed}.json")

seed_everything(seed)
t_start = time.time()
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    s.add_zmatrix(f"{DATA}/{z}")
s.get_total_degrees_of_freedom(verbose=False)

assert N_PARTICLES % N_SWARMS == 0
subswarm = N_PARTICLES // N_SWARMS
swarm = Swarm(s, n_particles=N_PARTICLES, n_swarms=N_SWARMS,
              global_update=False, global_update_freq=100,
              inertia="ranked", inertia_bounds=(0.4, 0.9),
              c1=1.5, c2=1.5, limit_velocity=True, vmax=cfg["vmax"])
external, internal = swarm.get_initial_positions()
_INITIAL_DIGEST = hashlib.sha256(
    np.ascontiguousarray(external, dtype=np.float64).tobytes()
    + np.ascontiguousarray(internal, dtype=np.float64).tobytes()).hexdigest()
settings = local.get_minimiser_settings(s)
settings.update(dict(save_CIF=False, use_progress_bar=False, verbose=False,
                      profile=os.environ.get("GALLOP_PROFILE", "0") != "0"))

first_solved = [None] * N_SWARMS
per_iter = []


def _subswarm_chi2() -> list[float]:
    """Return the current best chi-squared value per subswarm."""
    chi = swarm.best_chi_2
    return [float(chi[j*subswarm:(j+1)*subswarm].min())
            for j in range(N_SWARMS)]


def write_out(complete: bool) -> None:
    """Atomically write the current result JSON."""
    subs = _subswarm_chi2()
    out = dict(
        dataset=dataset, variant=variant, variant_legacy=variant_legacy,
        seed=seed, vmax=cfg["vmax"],
        profile=_PROFILE, profile_identity=_IDENTITY,
        initial_state_digest=_INITIAL_DIGEST,
        n_particles=N_PARTICLES, n_swarms=N_SWARMS, n_iters=N_ITERS,
        thresh=THRESH, complete=bool(complete),
        n_solved=int(sum(c < THRESH for c in subs)),
        subswarm_chi2=subs,
        first_solved_iter=first_solved,
        global_best=float(min(subs)),
        per_iter=per_iter,
        wall_s=time.time() - t_start,
        provenance=PROV,
    )
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, OUT)


for i in range(N_ITERS):
    t0 = time.perf_counter()
    result = local.minimise(s, external=np.asarray(external),
                            internal=np.asarray(internal),
                            run=i, start_time=t_start, **settings)
    t_min = time.perf_counter() - t0
    external, internal = swarm.update_position(result=result, verbose=False)
    subs = _subswarm_chi2()
    for j, c in enumerate(subs):
        if first_solved[j] is None and c < THRESH:
            first_solved[j] = i
    solved = int(sum(c < THRESH for c in subs))
    per_iter.append(dict(iter=i, best_chi2=float(min(subs)),
                         n_solved=solved, t_minimise_s=t_min))
    write_out(complete=False)
    print(f"  iter {i}: best {min(subs):9.2f} | solved {solved:3d}/{N_SWARMS} | "
          f"minimise {t_min:5.1f} s", flush=True)

write_out(complete=True)
subs = _subswarm_chi2()
n_solved = int(sum(c < THRESH for c in subs))
print(f"RESULT {dataset} {variant} seed={seed}: solved {n_solved}/{N_SWARMS} "
      f"| global best {min(subs):.2f} | wall {time.time()-t_start:.0f} s",
      flush=True)
