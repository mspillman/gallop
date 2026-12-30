# Local optimiser benchmark plan and status

**Status (paused for later):** LR calibration has completed in the local scratch
workspace. The remaining main sweep has not started. No benchmark code or
external data is committed to the repository. On resume, continue from the
scratch results and run one sequential GPU worker; do not launch concurrent CUDA
workers on the single RTX 2060.

**Scratch workspace:** `/home/mark/Documents/gallop-local-bench/` (outside git).

## Purpose

Determine sensible exploitation settings for the local optimiser paired with
PSO exploration:

- both **intensity χ²** and **profile χ²** tracks;
- lower χ² is better; do not use ground-truth χ² targets or global-minimum
  solve counts (complex datasets will rarely reach the global minimum from
  random starts);
- measure **convergence speed and rate** plus the distribution of achieved χ²,
  not just the final minimum;
- domain-specific defaults are allowed (decide later from the evidence);
- keep current library defaults unchanged until evidence supports a change.

## Datasets (local-only; not committed or packaged)

Development (6):

| Key | Data | Z-matrices | Refl | Profile pts | Ext / Int DoF |
|---|---|---|---:|---:|---:|
| `verap` | repo `Verap.sdi` | `CURHOM_1`, `CURHOM_2_13_tors` | 252 | 2,089 | 10 / 13 |
| `fam` | repo `Famotidine.sdi` | `FOGVIG03_1` | 228 | 4,708 | 7 / 7 |
| `selex` | `1_Husak/12. Selexipag ks/Selex.sdi` | `1_Husak/Selexipag/husak_1.zmatrix`, `husak_2.zmatrix` | 556 | 3,427 | 14 / 26 |
| `riton` | `6_Ritonavir/ritonavir_refit2.sdi` | `YIGPIO01_1.zmatrix` | 197 | 1,741 | 7 / 22 |
| `ornid` | `40_Ornidazole/ornidazole_refit.sdi` | `NETRUZ_AutoEdited_1..3.zmatrix` | 196 | 2,522 | 21 / 12 |
| `sorb` | `100_d-sorbitol/GLUCIT03_refit.sdi` | `GLUCIT03_1..3.zmatrix` | 197 | 2,213 | 21 / 15 |

Holdout (3; frozen for confirmation):

| Key | Data | Z-matrices | Refl | Profile pts | Ext / Int DoF |
|---|---|---|---:|---:|---:|
| `ctdmf2` | `101_CT_DMF2/CT_dmf2_refit.sdi` | `NILSEH_1..6.zmatrix` | 292 | 2,161 | 42 / 6 |
| `clarithro` | `27_Clarithromycin_monohydrate/Trihydrate correction/clarithromycin_tri.sdi` | `LAQSON01_1..4.zmatrix` | 233 | 2,402 | 28 / 8 |
| `lisinopril` | `57_Lisinopril_dihydrate/Lisinopril-2H20.sdi` | `GERWUX01_snip_1..3.zmatrix` | 183 | 1,840 | 13 / 16 |

Selexipag runs with `ignore_H_atoms=False`: `husak_2.zmatrix` has a refinable
torsion flag on a hydrogen row, so `ignore_H_atoms=True` creates a no-H torsion
count (12) that disagrees with the full internal DoF count (13). All other
datasets use `ignore_H_atoms=True`.

The scratch data root is
`/home/mark/Documents/gallop-local-bench/dash data/`. All nine datasets load and
have passed 10,000-start GPU readiness checks in both domains.

## Fixed benchmark conditions

- Domains: intensity χ² and profile χ².
- **10,000 paired seeded starts per cell** (4 seeds × 2,500 Latin-hypercube/Haar
  draws via `Swarm`), identical across arms, domains and budgets.
- Step budgets: **128, 256, 512, 1024** optimiser steps (run each budget
  separately; schedules depend on total `n_iterations`).
- CUDA float32; `include_dw_factors=True`; `include_PO=False`;
  `torsion_shadowing=False`; no restraints; all reflections/profile `step=1`.
- Sequential single GPU worker only. Concurrent workers on the single RTX 2060
  caused contention and pathological L-BFGS slowdowns (e.g. contended L-BFGS
  ~71 s/cell vs ~4–5 s uncontended) and must not be used.
- L-BFGS is **dropped for now**; remaining work covers the six gradient-based
  optimiser variants below. Existing completed L-BFGS calibration cells are
  ignored/excluded from LR selection.

## Factors and sweep

Per domain, **144 base configs** (6 optimisers × 4 losses × 6 schedules):

- Optimisers: Adam, DiffGrad, Yogi, SGD (momentum 0), SGD + momentum 0.9,
  SGD + Nesterov momentum 0.9 (base variants; hyperparameters refined later).
- Losses: `sum`, `sse`, `xlogx`, `log_sum` = `log(sum(chisqd))` with a safe
  positive floor.
- Schedules: `constant`, `sqrt`, `1cycle`, `cosine`, `warmup_cosine`, `wsd`.

### Schedule definitions

All decaying schedules use a **10% of peak LR floor** (no decay to zero):

- `constant`: peak LR throughout.
- `sqrt`: `peak / sqrt(step + 1)`, floored at `0.1 × peak`.
- `1cycle`: library 1cycle cycle between `0.1 × peak` and `peak`, 10% cooldown
  floored at `0.1 × peak`; preserves library beta/momentum modulation.
- `cosine`: cosine decay from peak to `0.1 × peak`; no warmup.
- `warmup_cosine`: 10% linear warmup from `0.1 × peak` to peak, then cosine
  decay to `0.1 × peak`.
- `wsd`: 10% linear warmup, stable 80%, linear decay to `0.1 × peak` over the
  final 10%.

Schedule shape fractions are fixed initially; refine them later on shortlisted
configs if warranted.

### Learning-rate calibration

- 11-point log grid: `1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1,
  3e-1, 1.0`.
- Calibration cell: 2,000 paired starts, 512 steps, summary stats only.
- Every optimiser/loss/schedule combination and domain gets its own LR; do not
  reuse one LR across optimisers or loss transforms.
- Completed LR calibration: **19,536/19,536 cells OK, 0 errors** (including
  now-excluded L-BFGS cells), 6 dev datasets × 2 domains × 148 former configs
  × 11 LRs. Analysis in scratch at
  `results/lr_calibration/analysis/` (regenerate filtered to 144 non-L-BFGS
  configs per domain when resuming).
- Calibration batch took ~8 h 50 min wall in total because the initial run used
  three concurrent workers before the sequential resume; per-cell timings were
  therefore contaminated for L-BFGS and partly for standard cells. Use
  uncontended single-worker measurements for future estimates.

### Optimiser hyperparameter refinement (later, shortlist only)

- SGD family: momentum `{0.5, 0.9, 0.95, 0.99}` × Nesterov `{False, True}`
  (Nesterov only with momentum > 0) plus plain SGD momentum 0 = 9 variants;
  `dampening=0`, `weight_decay=0`.
- Adam / DiffGrad / Yogi: `beta1 {0.5, 0.9, 0.95}` ×
  `beta2 {0.9, 0.99, 0.999}` at `eps=1e-8`, plus `eps {1e-6, 1e-4}` on the
  best beta pair = 11 variants per adaptive optimiser (33 total).
- Refinement scope: best `(loss, schedule)` combo per optimiser family per
  domain; 5-point local LR grid around the parent family's calibrated LR
  (1,000 starts), then evaluate variants at 512 steps / 5,000 starts.
- LR finder comparison: compare fixed calibrated LR against automated finder
  and finder settings (bounds, trial count/spacing, multiplier/adjustment rule,
  auto-multiplier on/off) on top 10 configs per domain × 2 domains × 6 dev
  datasets × 2 finder variants, plus downstream checks.
- L-BFGS settings (line search, `max_iter`, LR) are deferred with L-BFGS.

## Metrics (summary statistics only)

No full trajectories and no per-start arrays are saved.

Per cell save:

- Initial, best-so-far and final χ² distribution summaries: median, arithmetic
  mean, geometric mean, q05/q10/q25/q75/q90/q95/q99, log mean/std.
- Best-so-far summary quantiles at checkpoints
  `16, 32, 64, 128, 256, 512, 1024` (as applicable), plus ratios vs initial.
- Relative convergence milestones per start: reaching ≤90%, 75%, 50%, 25% and
  10% of that start's initial χ²; save cumulative hit fractions by checkpoint
  and first-hit histograms/quantiles (no per-start arrays).
- Reliability: non-finite/error counts, degraded-from-initial fraction,
  final-vs-best fraction.
- Cost: wall seconds, ms/step, evaluations/step, throughput.
- Run metadata/provenance: dataset, domain, config, LR, start provenance digest,
  device/library versions.

Aggregation/selection (scratch `analyze_lr_calibration.py`):

- Rank LRs per `(domain, config)` by mean across datasets of per-cell mean
  `log(best/initial)`; optionally report a plateau (default tolerance 0.02
  log-ratio) and plateau centre; require all six dev datasets for selection.
- Report top configs per domain with median best/initial, milestone fractions
  and convergence timing.

## Remaining stages and run counts (after LR calibration; L-BFGS dropped)

| Stage | Scope | Cells | Estimated single-worker time |
|---|---|---:|---:|
| LR finder | top 10 configs/domain × 2 × 6 dev × 2 variants + downstream checks | ~1,200 | ~1.0 h |
| Base main sweep | 144 configs × 2 domains × 6 dev × 4 budgets at 10k starts | 6,912 | ~9.2 h |
| Hyperparameter refinement | SGD 9 + adaptive 33 variants; local LR calibration + 512-step eval | 3,024 | ~2.4 h |
| Dev finalist budget curves | top 12 configs/domain × 2 × 6 dev × 4 budgets | 576 | ~0.8 h |
| Holdout confirmation | top 12 configs/domain × 2 × 3 holdout × 4 budgets | 288 | ~0.7 h |
| **Total remaining** |  | **~12,000** | **~14–16 h** |

These estimates use the measured calibration and 10k-start probe timings
(per-cell 512-step standard costs at 10k starts: ~1.6–1.8 s for
Verapamil/Famotidine, ~2–4 s Ornidazole, ~3.3 s D-sorbitol, ~8.8 s Ritonavir,
~12 s Selexipag; holdout ~4.5–12 s). They assume one sequential worker.

## Scratch tooling and artifacts

- `/home/mark/Documents/gallop-local-bench/lr_calibration.py` — resumable
  summary-only cell runner.
- `analyze_lr_calibration.py` — LR curves, plateau selection, top configs,
  Markdown/CSV output.
- `check_lr_calibration.py` — process/progress checker.
- `results/lr_calibration/` — calibration cells, logs, progress/complete JSON.
- `results/lr_calibration/analysis/` — current analysis outputs (includes
  L-BFGS; filter to non-L-BFGS before using for the main sweep).
- `pilot.py`, `results/pilot_v1..v3/` — earlier pilot runs and schedule
  prototypes.

Do not commit benchmark results or external dataset files to the repository.
When resuming, use one sequential GPU worker with persistent logs/progress and
summary-only outputs; pause and review after each stage.
