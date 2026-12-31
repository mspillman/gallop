# GALLOP validation tools (`tests/tools/`)

Standalone validation, equivalence and benchmark tools for the performance work
(fast-trig intensity kernels, the ZM→Cart Triton chain, the χ²/profile
identities, PSO experiments). They are **not** part of the `gallop` package:
`pyproject.toml` and `MANIFEST.in` exclude `tests*` from the wheel and source
distribution.

Each script inserts the repository root and `src/` on `sys.path`, so run them from
anywhere with the project environment:

```bash
uv run python tests/tools/final_bench.py
uv run pytest tests/core/test_backend_*.py
uv run python tests/tools/pso_analyse.py
```

Shared helper modules `tool_inputs.py` and `tool_data.py` are test-only
utilities for these scripts; they are not part of the `gallop` package.

## Data requirements

Only the repository-owned example data in `src/gallop/example_data/`
(Verapamil SG 2, Famotidine SG 14) is available on a clean checkout. The
external datasets used during development (D-sorbitol SG 18, Ritonavir SG 19,
Selexipag SG 14, CT-DMF2 SG 14) are **not part of the repository** and are
`.gitignore`d; tools that reference them only run when a local copy is
present in `src/gallop/example_data/` (see `tests/data/README.md`).

## Correctness and equivalence gates

The promoted ad-hoc check scripts have been ported to pytest and removed:

- chain/intensity/compile backend gates, fast-trig, fallback, layouts, cache and N=1/CIF: `tests/core/test_backend_*.py`
- end-to-end minimiser loop: `tests/optim/test_local.py`
- χ² identities: `tests/core/test_chisqd.py`
- permutation invariance: `tests/optim/test_permutation.py`
- ASU placement and layout round-trips: `tests/optim/test_swarm.py`
- intensity physics and space-group expansion: `tests/core/test_intensities.py`

Run the CPU suite with `uv run pytest -m "not cuda and not slow"`;
the fused/GPU checks are marked `triton` and run with `uv run pytest -m triton`.

## Shared helpers

| Module | Purpose |
|---|---|
| `tool_inputs.py` | Typed forwarding wrappers for the core geometry, intensity and chi-squared entry points (`geometry_from_inputs`, `intensities_from_inputs`, `intensity_chisqd`, `chisqd_from_inputs`, `clone_coordinates`). |
| `tool_data.py` | Repository-relative path resolution (`repo_path`) and optional local-dataset availability checks (`case_available`) so tools can skip external data that is not present. |

## Benchmarks

| Tool | Purpose |
|---|---|
| `zmbench.py` | Baseline per-stage benchmark of the reference inner loop (fresh process per stage, CUDA events, median of N). |
| `final_bench.py` | Shipped end-to-end stage timings (fresh process, available datasets; external cases skipped when absent). |
| `fast_trig_bench.py` | Intensity-stage timing for fast vs accurate trig. |
| `fast_trig_blocks.py` | Block-size sweep for the fused intensity kernels (defaults to repo-owned Verapamil; external cases skipped when absent). |
| `fast_trig_matrix.py` | Controlled four-configuration fast-trig/block matrix on available datasets; writes local-only `fast_trig_matrix_results.json` (gitignored). |
| `throughput_probe.py` | Real local-step particle-count throughput probe and auto-population recommendation on repo-owned Famotidine/Verapamil; keeps `--swarm-size` fixed while selecting the number of swarms (`--n-swarms` is the requested starting count), prints summary JSON/table and writes no timing artifacts unless a cache directory is supplied. |
| `triton_block_bench.py` | Candidate-grid block-size benchmark on repo-owned Famotidine/Verapamil for geometry, restraint and fast/accurate intensity families (the same candidate grids used by the default Auto Triton block modes); prints a summary table or JSON and writes no timing artifacts. |
| `profile_bench.py` | Profile χ² identity timing. |
| `profile_selex_bench.py` | Selexipag profile identity timing (external data). |
| `inner_loop_breakdown.py` | Per-stage breakdown of a full iteration. |
| `profile_restraints.py` | Restraint-pipeline cost breakdown on CPU/CUDA for high-count and low-count workloads, fused-vs-reference error metrics, clean-tree/kernel provenance and the threshold-driven go/no-go decision (`tests/baselines/restraint_profile.json`). |

## PSO tools

| Tool | Purpose |
|---|---|
| `pso_bench.py` | One PSO arm cell; writes progress JSON after every iteration (restarts from iteration 0 if re-run). |
| `pso_matrix.py` | Driver for a dataset's variant × seed matrix (calls `pso_bench.py`); skips complete cells and overwrites partial cells. |
| `pso_analyse.py` | McNemar / paired Wilcoxon / first-crossing analysis of `pso_bench_results/`. |
| `pso_converge.py` | Manual convergence protocol: seeds × repo-owned examples × arms, per-iteration best χ², iterations-to-threshold, final best χ²; cell-level progress JSON (complete cells skipped, partial cells overwritten); `--smoke` tiny CPU path (no timing claims). Run the full protocol when a long GPU budget is available. |
| `pso_bench_results/` | Local-only result JSONs (gitignored), including `profile/` and `archive_fast_trig0/`; never tracked because some derive from external datasets. |
| `pso_converge_results/` (and `pso_converge_smoke_results/` for `--smoke`) | Local-only convergence protocol JSON output (gitignored); compact enough to promote only in a curated evidence commit. |

## Golden baseline fixtures

| Tool | Purpose |
|---|---|
| `generate_baselines.py` | Captures the golden fixtures into `tests/fixtures/*.npz` + `tests/baselines/*.json` (reference CPU and fused CUDA; repo-owned data/synthetic CIFs; small N). `--backend/--dataset/--suite`. |
| `measure_compile_vs_reference.py` | Measures the explicit compile tier against the eager reference on CPU and non-Triton CUDA using packaged Famotidine (fresh subprocess per device; first-call and warm forward/backward timings, relative errors, break-even, compiled callable name and git SHA/dirty-tree provenance); writes `tests/baselines/compile_vs_reference.json` with the CPU-auto-selection rationale. |
| `compare_baselines.py` | Recomputes the fixtures from current code and checks them against the documented tolerance gates (per backend; CUDA non-determinism safe, no bitwise across runs/devices); exits non-zero on any failure. |
| `../baselines/restraint_profile.json` | Measured restraint setup/penalty/iteration breakdown for realistic and low-count workloads, fused-vs-reference forward/weighted-gradient errors, clean-tree and compiled-kernel provenance, and the threshold-driven go/no-go fused Triton decision (reference eager path remains the CPU/oracle path). |

The fixtures cover: `chain_*` (chain forward + weighted grads,
fixed-state per-iteration χ² + gradient norms, χ²-identity values/top-50 ranking,
N=1 and CIF χ²), `intensity_*` (intensity forward + weighted grads,
non-contiguous-`hkl` forward/grads, CIF coordinates/intensities/χ²),
`minimise_*` (10-iteration `local.minimise` run, final/best arrays, best
coordinates/intensities, profile χ²).

## Space-group coverage

The former branch-vs-fallback probe tools (`sg_oracle_probe.py` and
`reconcile_sg.py`) were retired when the hard-coded International Tables
intensity branches were deleted. Space-group expansion, systematic absences and
setting-aware affine behaviour are covered by `tests/core/test_intensities.py`
and `tests/core/test_space_group.py`.

## `repro/` — archived probes and negative results

`tests/tools/repro/` holds the archived probe scripts and result folders kept
for reproducibility: the Langevin/anneal/reheat experiments (negative — do not
promote), the old self-contained `triton_zm.py` prototype with its
`test_triton_zm.py` / `bench_triton_zm.py` / `debug_fwd.py` harnesses, and
earlier probe scripts (`chisqd_*`, `pso_*_probe`, `dsorbitol_check.py`,
`selexipag_check.py`, `intensity_check.py`, `fallback_bench.py`,
`split_probe.py`, `prep_intensity_probe.py`). They are not maintained and are exempt from the docstring/plan-jargon
rule; use the promoted tools above for current checks.

## Notes

* The heavy `tests/tools` scripts are **not** pytest tests; they are run
  manually and their output/evidence is recorded in the result files under
  `tests/tools/`.
* `zmbench.py` and the reference backend
  paths are the baseline: on a busy GPU prefer small particle counts.
