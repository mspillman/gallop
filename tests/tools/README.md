# GALLOP validation tools (`tests/tools/`)

Standalone validation, equivalence and benchmark tools for the performance work
(fast-trig intensity kernels, the ZM→Cart Triton chain, the χ²/profile
identities, PSO experiments). They are **not** part of the `gallop` package:
`pyproject.toml` excludes `tests*` from the wheel.

Promoted from the old top-level `triton_kernels/` directory in Phase 1.1. Each
script inserts the repository root on `sys.path`, so run them from anywhere
with the project interpreter:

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
| `fast_trig_check.py` | Fast-trig (`fast_cosf`/`fast_sinf`) paths against the accurate path, forward and **weighted** gradients, all datasets (external ones need local data). |
| `minimise_check.py` | End-to-end `local.minimise` run on both paths, results and wall time (GPU). |

The CPU-only checks `chi2_identity_check`, `profile_identity_check`,
`permutation_check` and `asu_layout_check` were ported to pytest in Phase 2.8
(`tests/core/test_chisqd.py`, `tests/optim/test_permutation.py`,
`tests/optim/test_swarm.py`) and removed; the remaining CUDA checks above will
be retired when the GPU suite lands.

## Benchmarks

| Tool | Purpose |
|---|---|
| `zmbench.py` | Baseline per-stage benchmark of the reference inner loop (fresh process per stage, CUDA events, median of N). |
| `final_bench.py` | Shipped end-to-end stage timings (fresh process, all datasets available). |
| `fast_trig_bench.py` | Intensity-stage timing for fast vs accurate trig. |
| `fast_trig_blocks.py` | Block-size sweep for the fused intensity kernels. |
| `fast_trig_matrix.py` | Controlled four-configuration fast-trig/block matrix; writes `fast_trig_matrix_results.json`. |
| `profile_bench.py` | Profile χ² identity timing. |
| `profile_selex_bench.py` | Selexipag profile identity timing (external data). |
| `inner_loop_breakdown.py` | Per-stage breakdown of a full iteration. |

## PSO tools

| Tool | Purpose |
|---|---|
| `pso_bench.py` | One PSO arm cell; resumable JSON written after every iteration. |
| `pso_matrix.py` | Resumable driver for a dataset's variant × seed matrix (calls `pso_bench.py`). |
| `pso_analyse.py` | McNemar / paired Wilcoxon / first-crossing analysis of `pso_bench_results/`. |
| `pso_converge.py` | PS-5 manual convergence protocol: seeds × repo-owned examples × arms, per-iteration best χ², iterations-to-threshold, final best χ²; resumable JSON; `--smoke` tiny CPU path (no timing claims). Real protocol run is deferred until the T-D38 clamp verdict. |
| `pso_bench_results/` | Curated tracked result JSONs, including `profile/` and `archive_fast_trig0/`. |

## Golden baseline fixtures (Phase 1.2 / 1.3)

| Tool | Purpose |
|---|---|
| `generate_baselines.py` | Captures the pre-refactor golden fixtures into `tests/fixtures/*.npz` + `tests/baselines/*.json` (reference CPU and fused CUDA; repo-owned data/synthetic CIFs; small N). `--backend/--dataset/--suite`. |
| `compare_baselines.py` | Recomputes the fixtures from current code and checks them against the target §10 tolerance gates (per backend; CUDA non-determinism safe, no bitwise across runs/devices); exits non-zero on any failure. |

Fixtures captured in Phase 1.2/1.3: `chain_*` (chain forward + weighted grads,
fixed-state per-iteration χ² + gradient norms, χ²-identity values/top-50 ranking,
N=1 and CIF χ²), `intensity_*` (intensity forward + weighted grads,
non-contiguous-`hkl` forward/grads, CIF coordinates/intensities/χ²),
`minimise_*` (10-iteration `local.minimise` run, final/best arrays, best
coordinates/intensities, profile χ²).

## Space-group tools

| Tool | Purpose |
|---|---|
| `sg_oracle_probe.py` | Audit tool: compares the hard-coded space-group branches with the generic symmetry-expansion fallback (defects D20–D22); pins `GALLOP_COMPILE_INTENSITIES=0`. |
| `reconcile_sg.py` | Verdict gate for the Phase 1.4 SG reconciliation: **fails loudly** on any of the 22 branches whose status is neither `verified_equal` nor an allowed `adjudicated:D2x` verdict (currently exits 1 listing SG 5/88/148; those behaviours are pinned in `tests/core/test_intensities.py`). |

## `repro/` — archived probes and negative results

`tests/tools/repro/` holds the archived probe scripts and result folders kept
for reproducibility: the Langevin/anneal/reheat experiments (negative — do not
promote), the old self-contained `triton_zm.py` prototype with its
`test_triton_zm.py` / `bench_triton_zm.py` / `debug_fwd.py` harnesses, and
earlier probe scripts (`chi2_*`, `pso_*_probe`, `dsorbitol_check.py`,
`selexipag_check.py`, `intensity_check.py`, `fallback_bench.py`,
`split_probe.py`, `prep_intensity_probe.py`). They are not maintained; use the
promoted tools above for current checks.

## Notes

* The heavy `tests/tools` scripts are **not** pytest tests (they predate the
  Phase 2 suite); they are run manually and their evidence is recorded in
  `plans/HANDOVER.md`.
* `zmbench.py` and the reference (`GALLOP_TRITON=0`, `GALLOP_COMPILE_INTENSITIES=0`)
  paths are the baseline: on a busy GPU prefer small particle counts.
