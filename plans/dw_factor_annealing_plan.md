# Debye-Waller factor annealing — Phase 1 plan

## Objective and hypothesis

High isotropic displacement parameters (Debye-Waller B factors) damp the
high-resolution contribution of the scattering prefix, which may smooth the
local-optimiser χ² hypersurface in the same spirit as the annealing described
in the "a better FOX" work. Phase 1 tests that hypothesis with the smallest
possible change and leaves the existing run path bit-for-bit unchanged when
the feature is disabled.

This phase deliberately covers **fixed global additive annealing only**:

- One global additive boost `ΔB(t)` (Å²) applied uniformly to every atom on top
  of the DW values already supplied by the Z-matrix or CIF input.
- `ΔB(t)` anneals from a configurable high start value to a configurable end
  value over the **outer GALLOP iterations**, independently for each
  independent GALLOP run.
- `ΔB = 0` reproduces the input DW factors exactly. The default end boost is
  zero so a completed run uses the input/realistic DW values.
- No learned DW parameters, no H/non-H split, no per-atom DW refinement and no
  within-LO per-step annealing in this phase.

## Settings contract

Add four fields to `CalculationSettings` (and mirror them on the frozen
runtime `Settings`), defaulting the feature off:

- `calculation.dw_annealing_enabled: bool = False`
- `calculation.dw_annealing_schedule: Literal["linear", "cosine"] = "linear"`
- `calculation.dw_annealing_start_boost: float = 20.0` (Å²)
- `calculation.dw_annealing_end_boost: float = 0.0` (Å²)

Validation: all numeric values must be finite; boosts must be non-negative and
`end <= start`; apply a practical upper bound (for example 500 Å²) to avoid
numerically meaningless schedules. Add them to the packaged `Default.json`,
the `FIELD_META` schema metadata at Expert level, and flat `GALLOP_*`
environment remapping automatically supplied by the settings composition root.
Setup UI controls can remain deferred until the experiment supports the mode;
the schema reference, JSON/preset files, environment variables and CLI/API
paths must accept the settings in Phase 1.

## Schedule semantics

For each independent GALLOP run, let `i` be the zero-based outer iteration
index in `[0, n_GALLOP_iters - 1]` and let
`t = i / max(n_GALLOP_iters - 1, 1)` (so a single-iteration run uses `t = 0`,
the start boost). For `linear`:

`ΔB(t) = start_boost + (end_boost - start_boost) * t`

For `cosine`:

`ΔB(t) = end_boost + (start_boost - end_boost) * 0.5 * (1 + cos(pi * t))`

The learning-rate search, when enabled, uses the iteration-zero (start) boost
so its trial evaluations match the first local-optimisation phase. The run
metadata and per-iteration result metadata must record the requested schedule,
the effective objective boost for that iteration, the final FOM boost and
whether DW annealing was active.

**Swarm FOM baseline.** Only the local optimiser objective uses the scheduled
`ΔB(t)`. After the local steps, the per-particle χ² FOM returned to the swarm
must be re-evaluated with the final DW factors (`end_boost`; zero by default so
the final baseline is the input DW factors), and the best H-inclusive/profile
references must use the same final baseline. This keeps all particle-best
comparisons and swarm updates on an even footing across iterations. The local
`minimise` API therefore has separate `dw_annealing_boost` (objective) and
`dw_annealing_final_boost` (FOM baseline) inputs, both propagated through the
multi-GPU worker configuration; when they are equal no extra forward pass is
needed, and when annealing is disabled both are zero.

## Prefix implementation

The existing input DW factors stay untouched in the scattering prefix builder.
The additive global boost is applied after the base prefix is built:

`prefix_boosted = prefix_base * exp(-ΔB * s²)`

where `s²` is the reflection-only reciprocal-space squared magnitude already
used by the scattering calculation (`g = H · reciprocal_lattice`, `s² = (|g| / 2)²`).
This keeps the expensive base scattering-prefix construction/cache reusable and
only adds a reflection-wise exponential multiply per outer iteration.

Integration points:

- Compute/carry the reflection `s²` factor once per run (or reuse the existing
  scattering helper) and apply the boost when constructing the per-iteration
  local-minimiser inputs.
- Pass the effective objective boost and final FOM baseline boost from `Runner`
  through `local_optimiser.minimise` and `MultiGpuBackend` to the input
  preparation/post-processing paths. Do not change the per-step local optimiser
  loop in Phase 1.
- Ensure the base-prefix cache can be reused across outer iterations: cache
  the unboosted prefix independently and apply the boost without invalidating
  the static scattering/tensor cache unnecessarily. Include the boost in any
  cache key that actually stores a boosted prefix.
- When `include_dw_factors=False`, annealing is a no-op (the prefix has no DW
  term); record that fact rather than applying a meaningless boost.
- Preserve existing RNG and baseline behaviour when disabled; no numerical
  change to any existing default run.

## Provenance and experiment visibility

- Record the annealing settings in the run snapshot settings and provenance
  automatically through the typed settings.
- Store each iteration's objective boost and final FOM boost in
  `RunResult.metadata` (under a `dw_annealing` mapping alongside
  schedule/enabled state, plus `dw_annealing_boost` and
  `dw_annealing_final_boost`) and emit both in runner logging/metadata so
  benchmark runs can reconstruct the schedule without parsing CIF strings.
  Saved local-optimiser trajectories/losses remain objective-path records;
  `result.chisqd`, `best_chisqd_with_h`, `profile_chisqd` and
  `calculated_profile` use the final DW baseline.
- Leave CIF atom-site B-factor output unchanged in Phase 1: with the default
  end boost of zero, final coordinates retain the input DW values; emitting
  arbitrary end-boost values in CIF output belongs to a later phase alongside
  learned/per-atom DW support.

## Validation plan

Tests:

- Schedule unit tests for linear and cosine endpoints, midpoints, single
  iteration and multiple independent runs (each run restarts the schedule).
- Prefix-factor tests comparing the boosted prefix against direct
  `exp(-ΔB s²)` application, including consistency across reference, compiled
  and fused intensity paths (with appropriate existing backend tolerances).
- Disabled-feature regression: baseline outputs and existing CPU/Triton/slow
  tests remain unchanged when the settings are defaults.
- Settings tests: validation bounds, defaults, grouped JSON round-trip,
  `GALLOP_*` environment binding, `Default.json`, schema metadata parity and
  settings-summary/provenance inclusion.
- Runner/local/minimiser plumbing: learning-rate search and every outer
  iteration receive the expected objective and final FOM boosts; the returned
  `result.chisqd`, `best_chisqd_with_h` and profile outputs match final-DW
  re-evaluation; `MultiGpuBackend` forwards both values;
  `include_dw_factors=False` skips the boost; metadata/log records both.
- Cache/fingerprint tests: particle/tuning cache keys and settings snapshots
  account for the new performance/provenance-relevant settings as appropriate.

Experiment (phase gate, not a gate on correctness):

- Fixed-seed comparisons on packaged Famotidine/Verapamil and, if useful,
  local-only benchmark datasets (never committed) with the feature disabled
  (baseline), and several start boosts (for example 10, 20, 40 Å²) with linear
  and cosine schedules, using the same iteration/seed settings.
- Compare solve rate, time to χ² milestones, final χ²/profile χ² and runtime
  overhead, not just final χ². Keep the feature off by default until evidence
  supports a default or further phases.
- Only after Phase 1 evidence: evaluate H/non-H split schedules, within-LO
  annealing and learned DW parameters in follow-up phases.


## Implementation status and preliminary experiment

Implemented as an off-by-default experimental feature with the four typed
settings, frozen runtime mirror, packaged defaults, expert schema metadata,
global additive prefix scaling, separate objective/final-FOM boosts through
Runner/local minimiser/multi-GPU, final-DW PSO/reference post-processing,
metadata/log provenance, and cache fingerprint coverage. The default/disabled
path performs no additional evaluation and remains numerically unchanged.

Preliminary fixed-seed packaged-example comparison (local-only experiment
script/results outside git): 1 independent run × 8 GALLOP iterations × 50 local
steps × 200 particles, constant seed 123/234/345, learning rate 0.05 with
1-cycle schedule, no LR search, manual particle count, CUDA fused backend.
Tested baseline (off), linear and cosine schedules with start boosts 10, 20, 40
Å² and end boost 0 Å² (settings permit up to 500 Å²). Median final best χ² /
median final profile χ²:

| config | Famotidine | Verapamil |
|---|---:|---:|
| baseline | 531.02 / 114.05 | 538.11 / 151.21 |
| linear 10 | 507.31 / 112.11 | 595.50 / 201.40 |
| linear 20 | 618.31 / 138.26 | 570.30 / 178.00 |
| linear 40 | 622.51 / 130.17 | 609.87 / 200.88 |
| cosine 10 | 495.89 / 126.72 | 569.87 / 176.43 |
| cosine 20 | 533.27 / 131.22 | 569.92 / 187.18 |
| cosine 40 | 618.51 / 133.97 | 595.66 / 179.28 |

This short-run sweep showed no consistent benefit over baseline (the seed-234
baseline was much better than every annealed arm on both examples), while
runtime was indistinguishable after the first warm-up. The feature therefore
stays off by default; longer/broader experiments are required before any
default change or follow-up phases (H/non-H split, within-LO annealing or
learned DW factors).
