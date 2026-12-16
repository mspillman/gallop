# PSO / ASU canonicalisation — working notes (session state)

Companion to `HANDOVER.md` §11. The current work is committed on branch `refactor`; historical notes below are kept for provenance.

## Variant names (renamed 2026 — see the table before reading results)

The harness variants were renamed because `pso_v025` looked like `vmax=0.25`,
when the `vmax` argument is actually **1.0**; `025` is the *effective* clamp as
a fraction of the wrap period. Names below are canonical, with the old name in
parentheses for the historical tables.

| variant | old name | state representation | clamp |
|---|---|---|---|
| `orig` | `original`, `orig_asu_off` | sin/cos (`WRAP=0`), no QUAT, no Haar, no ASU | old flat ±vmax |
| `orig_asu` | `orig_asu_on` | as `orig` | old flat ±vmax |
| `haar` | `haar` | sin/cos, Haar init, no ASU | old flat ±vmax |
| `haar_asu` | `haar_asu_on` | sin/cos, Haar init, ASU on | old flat ±vmax |
| `new_q25` | `pso_v025`, `v025_asu_on` | angle space + QUAT + Haar + ASU | 0.25 turn / π/2 |
| `new_q25_noasu` | `v025_asu_off` | angle space + QUAT + Haar | 0.25 turn / π/2 |
| `new_q50` | `pso_v050`, `v050_asu_on` | angle space + QUAT + Haar + ASU | 0.50 turn / π |
| `new_q15` | `pso_v015` | angle space + QUAT + Haar + ASU | 0.15 turn / 0.3π |
| `new_q10` | `pso_v010` | angle space + QUAT + Haar + ASU | 0.10 turn / 0.2π |
| `new_q05` | — | angle space + QUAT + Haar + ASU | 0.05 turn / 0.1π |
| `new_q10_noasu` / `new_q10_nohaar` / `new_q10_noquat` | — | leave-one-out at q10 | 0.10 turn |
| `new_q10_min` | — | WRAP + Haar only (no QUAT, no ASU) | 0.10 turn |
| `wrap_q10` | — | WRAP only, no Haar (unpaired: HAAR=0) | 0.10 turn |
| `new_q10_perm` / `new_q25_perm` | — | as new_q10/new_q25 + `GALLOP_PSO_PERM=1` | — |

`qNN` is the clamp per iteration as a fraction of the wrap period, not the
`vmax` argument (at the original hard-coded 0.25 clamp fraction, `q25` ⇒
`vmax=1.0`; after q10 was adopted the harness vmax values were rescaled and
`new_q10` now uses `vmax=1.0`). The old names still work as aliases in
`pso_bench.py` and `pso_analyse.py`, and the alias used is recorded as
`variant_legacy` in each result JSON.


## CORRECTION after independent review: seed-pairing holds only for HAAR=1 arms

* `GALLOP_PSO_HAAR=0` calls `qmc.LatinHypercube(...)` with no `rng`, so scipy
  seeds from OS entropy. **`orig` and `new_q25_nohaar` are not reproducible and
  are not paired with any other arm** — their five "seeds" are five independent
  500-subswarm draws. Evidence: sorbitol iter-0 best chi2 at seed 1234 is
  311.754 (`orig`), 281.986 (`new_q25_nohaar`), and 293.034 for all HAAR=1 arms
  (which agree bit-for-bit).
* Consequence: paired tests involving `orig` are invalid. `new_q10` vs `orig`
  is 63/500 vs 47/500, **Fisher exact p=0.129** (Mann-Whitney on chi2
  p=3.5e-4), not the paired p=0.0015 quoted below. `new_q10` vs `new_q25` and
  all other HAAR=1 pairs remain valid paired comparisons (same initial draw).
* `pso_analyse.py` now checks the HAAR flag and `initial_state_digest` and
  falls back to Fisher / Mann-Whitney when arms are unpaired; `pso_bench.py`
  records the initial-state digest, a working-tree code digest and UTC time.
  It also loads `archive_fast_trig0/` so old tables stay reproducible.
* The clamp is a fraction of the **cell edge**: 0.10 turn is 2.43 / 2.06 /
  0.49 A on sorbitol but 3.80 / 0.61 / 2.25 A on selexipag — the optimum need
  not transfer, so selexipag clamp points are needed.
* `orig`/`new_q25` sorbitol cells in the main dir are FAST_TRIG=0; the rest of
  the set is FAST_TRIG=1. The chi2 difference is ~3e-7 relative and cannot
  move a threshold-100 decision, but re-running is not a useful "consistency
  check": the HAAR=0 cells are fresh draws, so a re-run is a new sample.

## The feature

The PSO compares each particle against a gbest/pbest. Those references are
placements of the same structures, but a crystal has many equivalent
parameterisations, so two particles can describe the *same crystal* while being
parameter-distant — the swarm then drags them around each other for nothing.

Implemented so far: **space-group placement orbits**, handled as a
*minimal-image comparison* (not a state rewrite).

## Flags (default on except `GALLOP_PSO_PERM`; `=0` reverts)

| flag | effect |
|---|---|
| `GALLOP_PSO_WRAP` | angles-as-angles swarm state (translations in turns, torsions in rad); wrapped (minimal-image) differences; per-DoF clamp `vmax*period*PSO_CLAMP_FRACTION` (current 0.10: 0.10 turns / 0.2π / 0.2 quats at `vmax=1`) |
| `GALLOP_PSO_QUAT` | quaternion sign canonicalisation (q == -q) + tangent-space velocity projection |
| `GALLOP_PSO_HAAR` | Haar-uniform (LHC-stratified Marsaglia) seeded initial rotations |
| `GALLOP_PSO_ASU` | **minimal-image comparison against space-group images of the references** (on by default — so a plain run is an ASU-on run) |
| `GALLOP_PSO_PERM` | identical-fragment S_k permutation assignment/minimal image (default off) |

## What the ASU flag does now (`gallop/optim/swarm.py`)

* `_asu_setup()` — cached: space-group ops (proper rotations always; improper
  ones only for fragments whose mirror is representable — see
  `_mirror_representable()`: <3 atoms → yes; rigid → reflected shape congruent;
  flexible → all *fixed* dihedrals 0/pi), lattice matrices, per-fragment column
  slices and local frame atoms (atoms 0,1,2 of `initial_cartesian_no_H`).
* `_fragment_images()` — all representable images of one fragment placement,
  each **exactly refit** from the frame atoms (no hand-derived rotation
  formula: `R_p' = -M_loc @ R_p`, `t' = -t` was derived but the refit is used).
* `_minimal_image(ref, pos)` — per particle, per fragment, replace the
  reference's placement by its closest image (wrapped-turn distance +
  sign-agnostic quaternion chord). Single-row references are broadcast, so the
  gbest becomes an (N,D) matrix. Torsions pass through untouched.
* Called from `PSO_velocity_update` for both `particle_best_pos` and the gbest.
* **The particle state is never rewritten** — `update_position` leaves the local
  optimiser's output alone.
* `_canonicalise_external()` is kept **for diagnostics only** (duplicate-rate
  analysis); it is no longer called from the loop.

### Bug found and fixed (the reason for the rewrite)

The first implementation canonicalised the *state* (rewriting `external` in
`update_position`), with the representative chosen relative to the current best
particle. That gauge can flip between iterations, and while the *positions* were
re-canonicalised, the stored **pbest and velocity were not** — so the cognitive
pull and the inertia term contained a symmetry-op-sized mismatch. This
plausibly explains why ASU-on *hurt* on selexipag (factor-2 orbit on the
flexible fragments) and did nothing on verapamil (orbit = the chloride ion
only). Verification that the new version is exact: an equivalent reference is
recovered to ~1e-16 for verapamil [2,1], famotidine [2] and sorbitol [4,4,4]
(3 fragments) — **but only in the angle-space layout**, see next.

### Second defect: the helpers assumed the angle-space column layout

Found independently by an adversarial read-only review (and confirmed by
direct reading), then fixed. The two swarm layouts are:

```
WRAP=1  [ t_0 t_1 ... | q_0 q_1 ... | torsions ]
WRAP=0  [ sin(t_0)...sin(t_{m-1}) | cos(t_0)...cos(t_{m-1}) | q_0 q_1 ... | sin/cos(torsions) ]
```

* **D1** `_asu_setup` set the rotation start to `n_pos_tot` in both layouts; in
  the sin/cos layout the quaternions begin at `2*n_pos_tot`, so `WRAP=0` read
  the quaternions out of the translation cosine columns.
* **D2** `_placement_from_vec` / `_write_placement` used `len(pos)` (= 3, one
  fragment) as the cosine offset instead of the total translation count, so
  every fragment was paired with another fragment's columns.

Both are invisible with a single fragment (the offsets coincide) and in
`WRAP=1`. With two fragments and `WRAP=0` the reference handed to the velocity
update was scrambled in both fragments, so the pull pointed at a meaningless
point — which is exactly the observed pattern: `WRAP=0` ASU-on cells worse than
ASU-off, `WRAP=1` ASU-on cells better.

Fix (both halves, inside the ASU `TO REVERT` blocks): rotation start
`n_pos_tot if self._wrap_mode() else 2*n_pos_tot`; cosine offset
`self.Structure.total_position_degrees_of_freedom`. Verified with the reviewer's
reproducer: before the fix `WRAP=0` gave minimal-image residual **1.99** (and
translations off by half a turn) against `WRAP=1`'s 3e-15; after the fix all
four WRAP x QUAT combinations give ~2e-15. Regression test:
`tests/optim/test_swarm.py` (4 structures x both layouts, checks decode,
write round trip, minimal-image invariance, torsion pass-through; the original
`asu_layout_check.py` script was ported to pytest and deleted) -> PASS.

Note the reviewer's own reproducer indexes the *external* DoF array with
*position-vector* column slices, which coincides in `WRAP=1` but not `WRAP=0`;
same trap as `_asu_setup` had. Its pre-fix evidence is still valid (it encoded
the reference through `get_position_from_dof` before comparing).

Because the fix touches only the `WRAP=0` branches, `WRAP=1` results are
bit-identical (a control cell is re-run to confirm).

## Results so far (20 swarms x 1k particles, 10 iters, chi2 < 100 = solution)

**Verapamil** (SG 2, P-1; only the Cl ion has a non-trivial orbit; no identical
copies):

| base variant | WRAP | ASU off | ASU on (old, state-rewrite) | ASU on (minimal image, pre-fix) | ASU on (post layout fix) |
|---|---|---|---|---|---|
| original | 0 | 2,2,2 (6) | 5,2,3 (10) | 3,3,4 (10) | **4,3,5 (12)** |
| haar | 0 | 4,6,3 (13) | 5,6,3 (14) | 5,5,2 (12) | **7,6,3 (16)** |
| new_q25 | 1 | 4,4,4 (12) | 3,5,3 (11) | 5,4,5 (14) | 5,4,5 (14) - unchanged |
| new_q50 | 1 | 5,4,3 (12) | 6,6,2 (14) | 3,6,3 (12) | not re-run (WRAP=1 path unchanged) |
| pooled |   | 43 | 49 | 48 | 54 (WRAP=0 subset: 19 -> 22 -> 28) |

Global best 56.24 in every run. Reading:

* The two `WRAP=0` rows are the ones the layout defect corrupted. Post-fix they
  improve on the pre-fix values on every seed (`original` +2/+1/+3, `haar`
  +2/+1/+1) and now sit clearly above their ASU-off baselines (6 -> 12 and
  13 -> 16); in the `WRAP=0` subset, 19 -> 28 pooled.
* The pre-fix damage on verapamil was mild, as predicted from the mechanism:
  only the chloride ion's orbit is non-trivial, so only that one fragment was
  being scrambled (contrast selexipag, where both fragments were). The scale of
  the damage tracks the fraction of fragments processed, which is a further
  consistency check on the diagnosis.
* The `new_q25` control came back **bit-identical** (5, 56.24 vs 5, 56.24)
  after a code change to `_asu_setup` and the two helpers, confirming the fix
  reaches only the sin/cos branches and all previously reported `WRAP=1`
  numbers remain valid.
* So verapamil is no longer merely "not harmful": with the layout fixed it is
  mildly positive even on this weak quotient.

**Selexipag** (SG 14, P2_1/c, 2 identical 35-atom fragments, S_2 permutation):

| variant | WRAP | ASU off | ASU on (old, state-rewrite) | ASU on (minimal image, fixed) |
|---|---|---|---|---|
| original | 0 | 2,0,1 (67.1,?,?) | *(unknown - reconstruction)* | re-running |
| haar | 0 | 0,1,1 (109.8,64.4,52.4) | 0,0,0 (140.8,102.1,141.4) | re-running |
| new_q25 | 1 | 0,0,0 (104.2,106.4,256.7) | 0,0,0 (282,237,220) | **1,0,1 (76.6,164.0,92.5)** |
| new_q50 | 1 | 0,0,0 (284.8,240.1,278.8) | 0,0,0 (221,285,336) | 0,0,0 (289.6,172.5,261.5) |
| pooled | | 5 | 3 | 2 (+2 vs ASU off on the sound base) |

Only the `WRAP=1` rows are valid for the minimal-image implementation; the two
`WRAP=0` rows were produced through the layout defect above and are being
re-run. The `original` ASU-on old-implementation row is unknown (a
reconstruction that did not match the JSONs; only seed 3456 = `1 solved, 75.2`
survived, and seeds 1234/2345 of the ASU-off baseline were never recorded).

On the sound base (`new_q25`, `WRAP=1`): ASU off solves nothing (bests
104.2/106.4/256.7), the old state-rewriting version solves nothing and gets
worse (282/237/220), the fixed minimal-image version solves 2 of 3 seeds with
bests 76.6 and 92.5. That is the outcome the gauge-mismatch diagnosis
predicted. `new_q50` is a dead base either way (`vmax=2.0`), no solutions in
any configuration.

**Re-run history** (all seeds 1234/2345/3456): `befff17a1` (v025_asu_on +
orig_asu_on), `beeda6a36` (orig + haar, QUAT-off cells, after the quaternion
cover fix), `bcda2dfc4` (new_q50, chained). The QUAT-off re-run was still
contaminated by the layout defect; it is being repeated.

**Observed run cost** (post inner-loop work, uncontended): verapamil ~50 s per
cell, selexipag ~1.2 min per cell. Older selexipag timings (~265 s) are stale.

## 100x1k / 20-iteration sorbitol matrix (new protocol) — NEGATIVE for the bundle

First cell of the resumable 100-swarms-x-1000-particles protocol (the historical
GALLOP protocol; the tables above used 20x1k / 10 iterations). Five seeds per
arm, 20 GALLOP iterations, chi2 < 100, arms paired by seed (ASU does not change
initial positions, so both arms start from identical particles).

| seed | `orig` | `new_q25` | best chi2 orig | best chi2 new |
|---|---:|---:|---:|---:|
| 1234 | 9/100 | 10/100 | 26.33 | 27.19 |
| 2345 | 11/100 | 5/100 | 26.33 | 27.19 |
| 3456 | 11/100 | 7/100 | 26.33 | 27.19 |
| 4567 | 8/100 | 5/100 | 26.33 | 26.33 |
| 5678 | 8/100 | 4/100 | 26.33 | 32.34 |
| **pooled** | **47/500 (9.4%)** | **31/500 (6.2%)** | | |

Paired tests: McNemar exact on solved-at-final **p = 0.072**; paired Wilcoxon on
the mean solved-count curve **p = 0.0625** (the floor at five seeds - all five
seeds favour the baseline); first-crossing paired Wilcoxon **p = 0.015**, so the
new defaults solve later as well as less often.

The regression is at the deep end, not uniform:

| arm | subswarm chi2 median | <100 | <60 | <30 | global best reached |
|---|---:|---:|---:|---:|---|
| `orig` | 271.5 | 47 | 32 | 18 | 26.33 (5/5 seeds) |
| `new_q25` | 270.4 | 31 | 16 | 7 | 26.33 (2/5 seeds) |

Identical medians with a worse tail means the swarm explores comparably but
converges worse - this is not simply slower convergence.

**What this does not establish.** The arms toggle `WRAP + QUAT + HAAR + ASU`
together, so no single flag is implicated. And the earlier expectation that
sorbitol - three identical fragments, S_3 - would be ASU's strongest case was
never actually tested: **permutation symmetry is not implemented**; `_asu_setup`
handles space-group placement orbits only, so ASU cannot see sorbitol's
fragment swaps at all. Isolation arms (`haar`, `new_q25_noasu`, etc.) were completed as TODO 1.7
(9 arms x 5 seeds; see the isolation section below).

**Protocol note.** Within a matrix the arms are paired and share the intensity
backend, so the comparison is valid; across matrices it is not. The sorbitol
matrix ran with `GALLOP_TRITON_FAST_TRIG=0` and the selexipag matrix with `=1`.
Both are within the target section 10 gates (end-to-end chi2 ~3e-7 relative), so
this does not disturb either comparison, but do not compare absolute solve rates
between the two matrices.

## 100x1k / 20-iteration sorbitol flag isolation (9 arms) - the CLAMP is the cause

Nine arms, 5 seeds each, 20 GALLOP iterations, chi2 < 100, fast trig on,
~11.5 min per cell (was 22-25 min before fast trig: SG 18 is acentric and the
harness now runs FAST_TRITON=1). Arms are paired by seed.

| arm | clamp (turn) | solved/500 | % | best chi2 |
|---|---|---:|---:|---:|
| **`new_q10`** | **0.10** | **63** | **12.6** | 26.33 |
| `new_q15` | 0.15 | 50 | 10.0 | 26.33 |
| `orig` | old flat +/-vmax | 47 | 9.4 | 26.33 |
| `new_q25_nowrap` | old clamp, WRAP=0 | 47 | 9.4 | 26.33 |
| `new_q25_nohaar` | 0.25 | 45 | 9.0 | 26.33 |
| `new_q25_noasu` | 0.25 | 41 | 8.2 | 26.33 |
| `new_q25_noquat` | 0.25 | 38 | 7.6 | 26.33 |
| `new_q25` | 0.25 | 31 | 6.2 | 26.33 |
| `new_q50` | 0.50 | 17 | 3.4 | 26.33 |
| `new_q100` | 1.00 (= none) | 11 | 2.2 | 26.33 |
| `new_q75` | 0.75 | 8 | 1.6 | 26.33 |

Paired tests:

| comparison | counts | test | verdict |
|---|---|---|---|
| `new_q10` vs `new_q25` | 63 vs 31 | McNemar **p=0.00026**; paired chi2 **p=6.1e-11** | clamp is the dominant lever |
| `new_q25_nowrap` vs `new_q25` | 47 vs 31 | McNemar **p=0.048**; first-crossing p=0.045 | WRAP/clamp is the culprit |
| `new_q25_noasu` vs `new_q25` | 41 vs 31 | McNemar p=0.22 | ASU weak, not significant |
| `new_q15` vs `new_q10` | 50 vs 63 | McNemar p=0.22 | 0.10-0.15 indistinguishable |
| `new_q10` vs `orig` | 63 vs 47 | McNemar p=0.13; paired chi2 **p=0.0015** | promising; binary test underpowered |

### What this means

1. **The maintainer's large-step hypothesis is refuted, in the opposite
   direction.** Larger allowed steps are catastrophic (0.5 -> 3.4%, 0.75 -> 1.6%,
   1.0 -> 2.2% against a 9.4% baseline), and the curve improves monotonically as
   the clamp *tightens*: 0.25 -> 31, 0.15 -> 50, 0.10 -> 63. The quarter-turn
   clamp is too permissive, not too tight.
2. **The bundle regression is fully explained by WRAP and its clamp.**
   `new_q25_nowrap` scores exactly 47 = `orig`, so with WRAP off the other three
   flags (QUAT, HAAR, ASU) are net-neutral on sorbitol.
3. **`new_q10` is the first configuration this session to beat the original
   baseline** (12.6% vs 9.4%, 1.34x). The binary test is underpowered
   (p=0.13) but the paired continuous test is significant (p=0.0015), and the
   effect is consistent across all five seeds.
4. **Every arm reaches the same global best chi2 = 26.33.** The clamp governs
   the *reliability of finding* the solution, not the solution quality - the same
   signature seen in the selexipag matrix.

### Caveats

* The 0.10-turn optimum is tuned on **sorbitol only**. It must be checked on
  selexipag (SG 14) before being treated as a general setting; a clamp optimum
  could be structure-specific.
* The curve is still improving at the tightest tested value, so the optimum is
  at or below 0.10 turn. `new_q05` (0.05 turn) is queued to locate it.
* The `orig` and `new_q25` cells in this table ran at `FAST_TRIG=0` (their
  provenance records the variable as absent) while all the new arms ran at
  `FAST_TRIG=1`. Each comparison above is between arms that share a backend
  *except* `new_q10` vs `orig`; the numerical difference between backends is
  ~3e-7 relative in chi2, far too small to move a threshold-100 decision across
  500 subswarms, but the fast-trig-0 cells have been moved to
  `pso_bench_results/archive_fast_trig0/` and `orig`/`new_q25` are being re-run
  at `FAST_TRIG=1` so the whole set is backend-consistent.

## 100x1k / 40-iteration selexipag matrix (new protocol) - NEGATIVE, decisive

Three seeds per arm (cut from five for time; the maintainer's call), 100 swarms
x 1000 particles, 40 GALLOP iterations, chi2 < 100, fast trig on. Arms paired by
seed. Runtime 66.8-67.3 min per cell, 6.6 h total.

| seed | `orig` | `new_q25` | best chi2 orig | best chi2 new | median first crossing |
|---|---:|---:|---:|---:|---|
| 1234 | **29/100** | 11/100 | 48.79 | 62.10 | 18.0 vs 22.0 |
| 2345 | **27/100** | 14/100 | 46.21 | 57.54 | 23.0 vs 22.5 |
| 3456 | **21/100** | 17/100 | 48.09 | 53.29 | 16.0 vs 24.0 |
| **pooled** | **77/300 (25.7%)** | **42/300 (14.0%)** | | | 19.0 vs 22.5 |

- McNemar exact on solved-at-final: **p = 0.00092** (only-`orig` 71, only-`new_q25` 36).
- Paired Wilcoxon on first-crossing (censored): **p = 7.3e-5** - the new defaults
  solve *later* as well as less often.
- Global best worse in **3/3** seeds.
- Deep tail far worse: subswarm chi2 < 70 in **46 vs 12** cases, < 55 in **23 vs 1**.
- The solved-count curves diverge from ~iteration 13 and the gap widens
  monotonically (`orig` reaches 26/100 mean by iteration 39, `new_q25` plateaus at 14).
- Wall time is identical (99.9 s/iteration both arms), so this is not a speed confound.

### The pattern across datasets

| dataset | identical fragments | `orig` | `new_q25` | verdict |
|---|---|---:|---:|---|
| Verapamil (SG 2) | none | 43 (20x1k/10-it, pooled) | 54 | bundle **helped** |
| D-sorbitol (SG 18) | 3 x identical (S_3) | **47/500 (9.4%)** | 31/500 (6.2%) | bundle **hurt** (p=0.072) |
| Selexipag (SG 14) | 2 x identical (S_2) | **77/300 (25.7%)** | 42/300 (14.0%) | bundle **hurt** (p=0.0009) |

The two datasets where the bundle loses are exactly the two with **identical
fragments**, and the one where it wins has none (initial hypothesis — corrected
below: only selexipag has identical fragments; sorbitol's three copies are
similar-but-distinct, Z'=3). That is consistent with the
permutation hypothesis this document set out in the "Next" section below: for
identical copies the correct invariance group is the wreath product
S_k x (SG)^k, but `_asu_setup` only implements the (SG)^k part. With the swap
missing, the per-fragment minimal-image choice cannot fix a crossed labelling and
may pick *inconsistent* images between the two copies, so the social pull drags
the copies across each other - the failure mode predicted in the permutation
notes ("5/6 of particles start crossed ... the social pull drags both across").
This is a hypothesis, not a measurement: it predicts that `new_q25_noasu`
(new flags, ASU off) recovers most of the loss on both datasets.

**T-D38 consequence.** The new defaults as a bundle fail the improvement-or-parity
gate on 2 of 2 datasets tested at the historical 100x1k protocol. They should not
ship as defaults until the flag causing this is isolated and fixed or reverted.
**Status update:** the clamp was isolated as the main cause and q10 is now
provisionally adopted as the library default (revisit after the refactor).

### Open question: does `orig` match the historical baseline?

Anecdotal history for selexipag: ~18% success over 100 runs, median solution
iteration ~35 (100 iterations available). Here the `orig` arm solves **25.7% of
subswarms within only 40 iterations**, median first crossing 19. If the historical
"run" and this "subswarm" are the same unit, our `orig` is a much stronger
optimiser than the history suggests, which would mean the history's settings
differ (particles per swarm, inertia/vmax, n_swarms). The paired comparison above
is unaffected - it compares two arms under one protocol - but the absolute rates
should not be quoted as reproducing the historical baseline until calibrated.

## Permutation (S_k) symmetry — implemented, validated and wired (default off)

### CORRECTION (measured): D-sorbitol has no permutation symmetry

The table below asserts sorbitol has "3 identical copies (S_3)" and calls it the
strongest case. **That premise is wrong.** The three GLUCIT03_*.zmatrix files
have identical element sequences (CCCOCOCOOCOO) and identical connectivity, but
they are Z'=3 - three independently refined molecules with *different internal
geometry*: bond lengths 1.5357286 / 1.5193782 / 1.5331913 A, angles 116.860421 /
112.821015 / 112.330514 deg, and internal interatomic distances 0.13-0.21 A
apart. Swapping their parameter blocks changes the crystal, so the swap is NOT
chi-squared invariant and the permutation must not be applied.

Selexipag is the only genuine case in the packaged data: its two fragments are
bit-identical (max|dD2| = 0.0 exactly, internal distances identical).

Consequences:
* The "pattern across datasets" argument in this document - that the bundle
  regresses on "exactly the two datasets with identical fragments" - is
  **weaker than stated**: only selexipag has identical copies; sorbitol merely
  has similar ones. The selexipag regression (p=0.0009) is unaffected.
* Detection must compare **internal geometry**, not topology or counts, and must
  require the **identity atom mapping**. A general graph-isomorphism check (as
  proposed below) would be wrong twice over: it would wrongly accept fragments
  like sorbitol's, and an isomorphism under a non-identity relabelling is not
  expressible as a map on (t, q, torsions) anyway.
* Sorbitol is still a valid dataset for the clamp/flag sweep (that does not rely
  on permutation symmetry) but is a **negative control** for permutation work.

### Implementation status

`gallop/optim/permutation.py` implements it: exact-identity detection
(`detect_groups` / `identical`), layout-aware torsion column bookkeeping
(`torsion_columns`), a per-particle vectorised assignment over SG images plus the
torsion block (`permutation_minimal_image`), and exhaustive permutation
enumeration for k <= 4 with a Hungarian fallback. Validated standalone by
`tests/tools/permutation_check.py` (CPU only): selexipag accepted, sorbitol
rejected, no-op bit-identical in every case, swap invariance 1.9e-15 / 2.3e-15
in the two layouts. Wired into `Swarm._minimal_image` behind `GALLOP_PSO_PERM` (default off); nothing changes unless enabled.
The integration point is `Swarm._minimal_image`, behind a `GALLOP_PSO_PERM` flag
(default off), to be wired once the sorbitol isolation run finishes (editing
`swarm.py` mid-run is what killed a matrix cell earlier in this session).

Three bugs found while validating, worth remembering as they are all silent
corruption rather than crashes: the image must be written into the *particle's*
copy index (inverse permutation), not the reference's; torsions travel with the
block and `_write_placement` does not move them; and in WRAP=0 both the
translation and torsion blocks are split into all-sines-then-all-cosines ranges,
so column bookkeeping must not assume one contiguous slice.

---

## Original design sketch (superseded where it conflicts with the above)

Facts (measured, from the z-matrices):

| structure | fragments | identical copies | permutation group |
|---|---|---|---|
| Verapamil | Cl + C27N2O4 | none | trivial (control) |
| Selexipag | 2 x C26N4O4S (35 atoms, 13 torsions) | [0,1] | S_2 |
| D-sorbitol | 3 x C6O6 (12 atoms, 5 torsions) | [0,1,2] | S_3 |

* Swapping two identical fragments' **entire blocks (placement + torsions)**
  leaves the point set unchanged, so chi2 is exactly invariant. This holds
  whether or not the copies are bonded (an earlier note claiming independence
  was needed was wrong). The one failure mode is two fragments related by a
  *mirror* (enantiomeric halves) — validate by swap-and-compare-chi2.
* Why it matters more than the space-group orbit: it is pervasive. For sorbitol
  a particle has a 1/6 chance of agreeing with the gbest's labelling, i.e. 5/6
  of particles start "crossed" (particle copy B sits where gbest copy A sits),
  so the social pull drags both across. Selexipag: 1/2 crossed. Also inflates
  solution counts (same crystal, different labelling).
* Detection: element multiset + atom count + refinable-torsion count, then a
  real graph-isomorphism check up to atom labelling (colour refinement with
  element labels, backtracking fallback — molecules are <= 50 atoms). Cheap
  invariants alone are not enough (an early fingerprint attempt gave a false
  negative on sorbitol).
* Exploitation: it is an **assignment**, not a single image. Per identical-copy
  group, build `C[i][j]` = distance between the particle's copy i and the
  reference's copy j, minimised over that block's space-group images, including
  the torsion-block difference (torsions travel with the block). Solve the
  assignment (Hungarian, or brute-force k! for k <= 4) and write the reference's
  blocks in the matched order. Composes with the space-group rule: the full
  group is the wreath product S_k x (SG)^k.
* Open question: the cost mixes units (turns / radians / quaternion chord) —
  needs a weighting, worth exposing rather than hard-coding.
* Test order: sorbitol first (S_3, strongest), then selexipag (S_2); verapamil
  must remain a strict no-op.

## Harness

```bash
# variants in tests/tools/pso_bench.py: orig, orig_asu, haar, haar_asu,
# new_q25, new_q25_noasu, new_q50, new_q15, new_q10. The historical protocol
# (100 swarms x 1000 particles) is n_particles=100000 n_swarms=100; drive the
# whole matrix with pso_matrix.py and analyse with pso_analyse.py.
# Results -> tests/tools/pso_bench_results/
.venv/bin/python tests/tools/pso_bench.py <verap|fam|sorb|riton|selexipag> <variant> <seed>
```

**No more ambient-flag trap.** Every variant now sets `GALLOP_PSO_WRAP`,
`GALLOP_PSO_QUAT`, `GALLOP_PSO_HAAR` and `GALLOP_PSO_ASU` explicitly, so a
result cannot depend on what happened to be exported in the shell. (The old
harness left ASU unset for `original`/`haar`, which silently made those cells
ASU-on; the historical "ASU off" columns came from an external export.) Each
JSON records the full `GALLOP_*` environment, git SHA and library versions, and
carries `variant` + `variant_legacy`.

Other harnesses from earlier work: `inner_loop_breakdown.py` (inner-loop
timings), `pso_probe.py` (instrumented outer loop), `pso_symmetry_test.py`
(torsion/rotor/enantiomer audit), and `tests/optim/test_swarm.py` (layout
regression tests for the ASU placement helpers - run them after touching them).

## Open items from the adversarial review (all P2, none the bug)

* `_mirror_representable` (`swarm.py` ~78-110): the dihedral guard only runs
  when there are both fixed and refinable dihedrals; a flexible fragment whose
  reference conformation happens to be achiral can pass the Kabsch test and
  admit improper operations, which the model cannot represent. For selexipag
  the fixed chirality-defining dihedrals make it return False, so this did NOT
  cause the observed damage, but it is worth guarding.
* Metric mismatch in `WRAP=0`: the image is selected by wrapped-turn distance +
  quaternion chord, while the update takes raw sin/cos (and, with QUAT=0, raw
  quaternion) differences, so the argmin is not exactly the argmin of the pull.
  Second-order once the layout is right; worth revisiting if `WRAP=0` runs are
  ever the default.
* `_canonicalise_external` has no callers - dead code, candidate for deletion.
  It does its own column arithmetic, so if it is ever revived it needs the same
  layout treatment.
* Confirmed not bugs: per-fragment (rather than whole-ASU) operation
  application is sound for the union-of-orbits crystal model; the 2-D broadcast
  gbest path makes a per-particle sign decision on `axis=1`, so particles are
  not mixed.
