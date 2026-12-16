# GALLOP validation tools (`tests/tools/`)

Standalone validation, equivalence and benchmark tools for the performance work
(fast-trig intensity kernels, the ZM→Cart Triton chain, the χ²/profile
identities, PSO experiments). They are **not** part of the `gallop` package:
`pyproject.toml` excludes `tests*` from the wheel.

Each script inserts the repository root on `sys.path`, so run them from
anywhere with the project interpreter:

```bash
.venv/bin/python tests/tools/integration_check.py
.venv/bin/python -m pytest tests/optim/test_permutation.py
.venv/bin/python tests/tools/pso_analyse.py selexipag new_q25 orig
```

## Data requirements

Only the repository-owned example data in `gallop/example_data/`
(Verapamil SG 2, Famotidine SG 14) is available on a clean checkout. The
external datasets used during development (D-sorbitol SG 18, Ritonavir SG 19,
Selexipag SG 14, CT-DMF2 SG 14) are **not part of the repository** and are
`.gitignore`d; tools that reference them only run when a local copy is
present in `gallop/example_data/` (see `tests/data/README.md`).

## Correctness and equivalence gates

| Tool | What it checks |
|---|---|
| `integration_check.py` | Wired-in Triton ZM→Cart chain vs reference through the real χ² pipeline: coordinates, χ², weighted gradients, timing. |
| `fallback_check.py` | Fused intensity kernels vs reference on the cases they cover. |
| `fast_trig_check.py` | Fast-trig (`fast_cosf`/`fast_sinf`) paths against the accurate path, forward and **weighted** gradients, end-to-end χ², on available datasets (external ones skipped with a message when absent). |
| `minimise_check.py` | End-to-end `local.minimise` run on both paths, results and wall time (GPU). |

The CPU-only checks covering χ² identities, permutation invariance and ASU
layout were ported to pytest (`tests/core/test_chisqd.py`,
`tests/optim/test_permutation.py`, `tests/optim/test_swarm.py`) and removed;
the remaining CUDA checks above will be retired when their GPU pytest
coverage lands.

## Benchmarks

| Tool | Purpose |
|---|---|
| `zmbench.py` | Baseline per-stage benchmark of the reference inner loop (fresh process per stage, CUDA events, median of N). |
| `final_bench.py` | Shipped end-to-end stage timings (fresh process, available datasets; external cases skipped when absent). |
| `fast_trig_bench.py` | Intensity-stage timing for fast vs accurate trig. |
| `fast_trig_blocks.py` | Block-size sweep for the fused intensity kernels (defaults to repo-owned Verapamil; external cases skipped when absent). |
| `fast_trig_matrix.py` | Controlled four-configuration fast-trig/block matrix on available datasets; writes local-only `fast_trig_matrix_results.json` (gitignored). |
| `profile_bench.py` | Profile χ² identity timing. |
| `profile_selex_bench.py` | Selexipag profile identity timing (external data). |
| `inner_loop_breakdown.py` | Per-stage breakdown of a full iteration. |

## PSO tools

| Tool | Purpose |
|---|---|
| `pso_bench.py` | One PSO arm cell; writes progress JSON after every iteration (restarts from iteration 0 if re-run). |
| `pso_matrix.py` | Driver for a dataset's variant × seed matrix (calls `pso_bench.py`); skips complete cells and overwrites partial cells. |
| `pso_analyse.py` | McNemar / paired Wilcoxon / first-crossing analysis of `pso_bench_results/`. |
| `pso_converge.py` | Manual convergence protocol: seeds × repo-owned examples × arms, per-iteration best χ², iterations-to-threshold, final best χ²; cell-level progress JSON (complete cells skipped, partial cells overwritten); `--smoke` tiny CPU path (no timing claims). Real protocol run is deferred until after the refactor gate. |
| `pso_bench_results/` | Local-only result JSONs (gitignored), including `profile/` and `archive_fast_trig0/`; never tracked because some derive from external datasets. |
| `pso_converge_results/` | Local-only convergence protocol JSON output (gitignored); compact enough to promote only in a curated evidence commit. |

## Golden baseline fixtures

| Tool | Purpose |
|---|---|
| `generate_baselines.py` | Captures the golden fixtures into `tests/fixtures/*.npz` + `tests/baselines/*.json` (reference CPU and fused CUDA; repo-owned data/synthetic CIFs; small N). `--backend/--dataset/--suite`. |
| `compare_baselines.py` | Recomputes the fixtures from current code and checks them against the documented tolerance gates (per backend; CUDA non-determinism safe, no bitwise across runs/devices); exits non-zero on any failure. |

The fixtures cover: `chain_*` (chain forward + weighted grads,
fixed-state per-iteration χ² + gradient norms, χ²-identity values/top-50 ranking,
N=1 and CIF χ²), `intensity_*` (intensity forward + weighted grads,
non-contiguous-`hkl` forward/grads, CIF coordinates/intensities/χ²),
`minimise_*` (10-iteration `local.minimise` run, final/best arrays, best
coordinates/intensities, profile χ²).

## Space-group tools

| Tool | Purpose |
|---|---|
| `sg_oracle_probe.py` | Audit tool: compares the hard-coded space-group branches with the generic symmetry-expansion fallback (SG 5, SG 88 and SG 148 known discrepancies); pins `GALLOP_COMPILE_INTENSITIES=0`. |
| `reconcile_sg.py` | Space-group branch reconciliation gate: **fails loudly** on any of the 22 branches whose status is neither `verified_equal` nor an accepted known-discrepancy verdict (currently exits 1 listing SG 5/88/148; those behaviours are pinned in `tests/core/test_intensities.py`). |

## `repro/` — archived probes and negative results

`tests/tools/repro/` holds the archived probe scripts and result folders kept
for reproducibility: the Langevin/anneal/reheat experiments (negative — do not
promote), the old self-contained `triton_zm.py` prototype with its
`test_triton_zm.py` / `bench_triton_zm.py` / `debug_fwd.py` harnesses, and
earlier probe scripts (`chi2_*`, `pso_*_probe`, `dsorbitol_check.py`,
`selexipag_check.py`, `intensity_check.py`, `fallback_bench.py`,
`split_probe.py`, `prep_intensity_probe.py`). They are not maintained and are exempt from the docstring/plan-jargon
rule; use the promoted tools above for current checks.

## Notes

* The heavy `tests/tools` scripts are **not** pytest tests; they are run
  manually and their output/evidence is recorded in the result files under
  `tests/tools/`.
* `zmbench.py` and the reference (`GALLOP_TRITON=0`, `GALLOP_COMPILE_INTENSITIES=0`)
  paths are the baseline: on a busy GPU prefer small particle counts.
