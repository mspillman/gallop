# Throughput and Triton Auto-Tuning Plan

**Status:** implemented and verified (Triton and particle auto defaults; tuning correctness fixes).
**Related work:** `plans/TODO.md`, `plans/local_optimiser_benchmark_plan.md`,
`plans/HANDOVER.md`.

### Implementation summary

- **Particle auto population:** default
  `pso.particle_count_mode="auto_throughput"` (`auto_max_particles`,
  `auto_memory_fraction`, `auto_probe_seconds`; Manual remains selectable)
  optimises strict per-local-optimiser-step throughput
  (`candidate_particles / median_step_seconds`) through the real local step
  path on a single CUDA device. It probes a fixed whole-swarm grid independent
  of hidden manual `n_swarms`, keeps `swarm_size` fixed and selects the
  candidate with the highest combined measured per-step throughput (argmax;
  equal-throughput ties prefer the smaller candidate); `n_swarms` is resolved
  in whole-swarm multiples. Measurements use 3 warm-ups, 15 timed steps per
  candidate, and 3 alternating-order measurement passes by default (45 timed
  samples combined per candidate), require at least 3 timed samples, and record
  sample count, MAD and range. Plateau stopping compares each candidate
  with the running best: gains at or below `plateau_gain_threshold` (default
  3%), equal results and regressions count as confirmations, and the sweep
  stops after 3 consecutive confirmations once at least 5 successful candidates
  have been measured. A later gain above the threshold resets the streak and is
  probed, while monotone micro-noise plateaus in bounded candidates; time and
  memory pre-estimate/OOM stops remain. Partial/truncation-dependent probes
  (time budget, insufficient samples, candidate error, memory budget,
  out-of-memory) are never cached or reused. CPU, multi-GPU and any
  probe/runtime failure return a cap-bounded fallback population with
  `fallback` provenance and a non-blocking warning; a positive
  `auto_max_particles` cap must be at least `swarm_size` and clamps configured
  fallback totals to the largest whole-swarm multiple at or below the cap; the
  resolved capped population is also used for Triton input preparation. The
  particle cache key uses content-only structure fingerprints
  (no filenames/paths), deterministic backend metadata, all backend settings
  and the resolved probe CUDA kernel block configuration, so estimates are
  reusable by matching runs and backend/kernel changes invalidate them.
  Provenance records effective `n_swarms`,
  `swarm_size`, `total_particles`, stop reason, probe elapsed time, sample
  dispersion, and probe versus run CUDA kernel block configuration. When
  automatic Triton block resolution selects blocks that differ from the initial
  particle-probe configuration, the particle probe is re-run with those
  resolved run blocks (using the same cache/provenance contract) so the
  estimate's predicted timings match the blocks the run executes. The
  `triton_config_matches_run` flag remains as a diagnostic for inconsistent or
  legacy results. Internal particle chunking, time-budget selection and
  multi-GPU tuning remain out of scope for v1.
- **Repeated probing:** after the first plateau-confirmed sweep, the measured
  candidate sequence is repeated across `probe_repeats` passes (default 3;
  odd passes reverse candidate order) and all raw timed samples are combined
  per candidate before argmax selection. Time/memory/OOM/candidate failures
  during repeats stop the probe with a non-cacheable stop reason. Sub-second
  estimates remain cheap enough for three passes; `probe_repeats` is part of
  the particle cache key and the cache payload version was bumped.
- **Triton block tuning:** `backend.triton_block_mode="auto"` and
  `backend.intensity_triton_blocks="auto"` are the defaults and tune
  geometry/restraint/ZM sample blocks and fast/accurate intensity block tuples
  with a persistent hardware/runtime/shape-keyed cache and tested-default
  fallback. Manual sample blocks (`triton_block_mode="manual"`) and tested
  default intensity blocks (`intensity_triton_blocks="default"`) remain
  selectable; on CPU, reference or unsupported backends auto falls back to
  tested defaults with warnings. `torch.compile(mode="max-autotune")` remains a
  separate future spike (Inductor kernels, not hand-written Triton).
- **Runtime/UI integration:** `gallop.tuning` provides shared records, plateau
  selection, fingerprinting and atomic cache; `gallop.api.particle_tuning` and
  `gallop.core.backends.triton_tuning` provide probing/tuning;
  `gallop.api.run_tuning` resolves both in `Runner`/preflight; the browser UI
  exposes Estimate/Recompute, tuning phase/provenance and effective swarm
  counts/totals in snapshots and manifests. Schema metadata carries friendly
  `option_labels` and CUDA-kernel wording for tuning enums.
- **Tools/tests:** `tests/tools/throughput_probe.py`,
  `tests/tools/triton_block_bench.py`, CPU/GPU-focused tests, and CI/audit gates
  cover manual/default equivalence, fallbacks, cache invalidation, recorded
  knife-edge replay, noise robustness, JSON provenance and UI workflows.

**Original plan (kept below for reference).**

This document covers two related but separate performance-tuning features:

1. **Particle-count / batch-size throughput tuning** for a given structure,
   settings and GPU.
2. **Triton kernel block-size auto-tuning** for the fused geometry, restraint,
   ZM and intensity kernels.

They share probe, caching, provenance and UI patterns, but should be evaluated
and shipped as separate opt-in stages so timing effects are not confounded.

---

## Part 1 — Particle-count throughput auto-tuning

### 1.1 Goal

Provide an opt-in way to measure and choose the particle count / batch size
that maximises throughput for the current structure, run configuration and
device, instead of requiring users to benchmark particle counts manually.

Example motivating observation:

- 10k particles: ~4 s per iteration ≈ 2,500 particles/s
- 20k particles: ~6.5 s per iteration ≈ 3,080 particles/s

The larger batch is more efficient per particle because GPU utilisation
improves and fixed per-step overhead is amortised. The optimum depends on the
structure, reflections, profile data, restraints, settings, backend and
available memory — not just the GPU model.

### 1.2 Two distinct knobs

Do not conflate these:

1. **Internal local-optimisation batch size** — how many particles are
   evaluated in one forward/backward pass. This is an execution detail and the
   safest automatic-tuning target.
2. **Total PSO population size** — `n_swarms × swarm_size`. Changing this
   changes search behaviour, convergence and work per iteration, not merely
   speed.

Recommended default: tune the **execution batch size** first. Enable automatic
**population** selection only as an explicit opt-in mode, and show the
predicted per-iteration time and iteration-time/quality trade-off before
launch.

### 1.3 Why automatic measurement is feasible

For a fixed configuration, iteration time is approximately:

```text
T_iteration(N) ≈ n_LO_iters × T_LO_step(N) + T_PSO(N) + fixed overhead
```

At small `N`, fixed per-step overhead and GPU under-utilisation dominate.
Throughput `N / T_step(N)` rises with `N` until occupancy/memory saturates.
The calibration must therefore use the actual validated structure and settings:

- parsed structure, atoms, fragments, DoF, reflection set and profile data;
- restraints and any settings that change kernel shape/topology;
- resolved device/backend, dtype, compile mode and `triton_block_s`;
- loss, preferred-orientation/Debye–Waller/profile settings, H handling,
  reflection subset and `Z_prime`;
- realistic memory state on the target device.

### 1.4 Calibration algorithm

1. **Resolve execution context before probing.**
   - Resolve device, backend tier and fallback/compile state.
   - Warm up compilation, kernel loading and allocator before timing.
   - Record the exact settings and structure/shape fingerprint used for the
     probe.

2. **Establish a memory ceiling.**
   - Measure incremental GPU memory as a function of `N` using PyTorch memory
     stats/free-memory queries.
   - Keep a safety margin for PSO state, host/device copies, CIF output,
     allocator fragmentation and background processes.
   - If a candidate OOMs, discard it and reduce the candidate; do not fail the
     calibration.
   - Respect an optional user-provided `max_particles` cap.

3. **Probe a small adaptive candidate set.**
   - Start with log-spaced candidates such as `1k, 2k, 4k, 8k, 16k, 32k, ...`
     up to the memory/user cap, including the currently configured population
     and nearby whole multiples of the fixed `swarm_size`.
   - For each candidate: warm up, time several local-optimiser steps with
     explicit device synchronisation, take medians, and record peak memory.
   - Measure PSO update/host overhead separately so the prediction can model a
     full iteration rather than only one local step.
   - Stop when throughput has plateaued (e.g. <3–5% gain over the previous
     candidate), the memory cap is reached, or a probe time budget expires.

4. **Choose a conservative plateau point.**
   - Prefer the smallest candidate within a small tolerance of maximum
     throughput, e.g. smallest `N` with throughput within 5% of max observed.
   - Avoid choosing the absolute fastest point at the memory edge for a
     marginal gain.
   - Optionally support a per-iteration time-budget mode: choose the largest
     `N` whose predicted full-iteration time fits the budget.
   - Return the full measured curve plus the selected count, predicted
     iteration time, particles/s and memory estimate.

5. **Runtime application.**
   - For a **batch-size** result larger than the configured population, keep
     the requested PSO population and use internal chunking only after verifying
     mathematical equivalence for the active loss/restraint configuration.
   - For an **auto-population** result, keep `swarm_size` fixed, select the
     number of swarms `n_swarms` (as whole-swarm multiples of the fixed
     per-swarm size) and report the concrete resolved swarm count and total.
   - Freeze the resolved count and probe metadata in the run snapshot; tuning
     time must be a visible preparation phase, not counted as optimisation
     time.

### 1.5 Chunking caveat

Chunking local optimisation across particle blocks is **not** automatically
equivalent for every loss/restraint configuration:

- global reductions such as `log_sum` / `log_mean` couple particles through a
  shared denominator;
- restraint weighting via `min_chisqd` depends on the global best particle;
- optimiser state and learning-rate schedule must remain per-particle and
  step-consistent;
- PSO updates still require all particles' final χ² values.

Therefore, keep automatic **population** selection separate from internal
batch chunking. Any chunking implementation must prove particle separability
or implement explicit global-reduction passes and add equivalence tests
against the unchunked path.

### 1.6 Configuration and UI/API surface

Proposed opt-in settings (names to be finalised before implementation):

- `pso.particle_count_mode: "manual" | "auto_throughput"`
- optional `pso.max_particles`
- optional `pso.throughput_memory_fraction`
- optional `pso.throughput_probe_seconds`
- optional selection objective: maximum throughput or fit an iteration-time
  budget

UI:

- Setup → Run settings / Hardware card: “Auto-tune particle count for this GPU
  and structure”.
- An “Estimate throughput” action that runs/stores the probe without launching
  a run and displays the curve, recommendation, predicted per-iteration time,
  memory estimate and cache/probe provenance.
- Review & Launch shows resolved particles and whether the value came from
  manual input, cache or a fresh probe.
- Manual override always wins; “Recompute” invalidates the cache.

API/library:

- Expose a tuning function/endpoint accepting validated structure/run
  configuration and returning the probe curve and recommendation.
- Report a distinct tuning/preparation phase in progress events/logs.
- **Implemented artifact contract:** launch snapshots are written before tuning
  preparation. `settings.json`, `provenance.request.settings` and
  `manifest.settings` retain the requested settings and tuning modes so reruns
  and duplicates reproduce the requested configuration and re-resolve from the
  tuning cache. Effective concrete values are recorded in
  `settings_summary`, `metadata.tuning` (mirrored to `provenance.metadata` and
  `manifest.metadata`) and the `tuning.resolved` event; the snapshot,
  provenance and manifest carry the same summary/tuning payloads.

### 1.7 Cache and provenance

Cache probe results under the workspace/user library with a schema version and
timestamp. Key on:

- Gallop version;
- GPU name, compute capability and relevant runtime/driver identifiers;
- PyTorch/Triton/CUDA versions;
- resolved backend, compile mode and kernel block settings;
- structure fingerprint: atoms, fragments, DoF, reflections, profile length,
  restraints;
- all performance-relevant settings (dtype, device, loss, profile/PO/DW,
  H-removal, reflection subset, torsion shadowing, PSO representation/flags,
  etc.).

Invalidate when hardware, runtime, structure or settings change; allow forced
recomputation and report cache age. Record requested mode, resolved particle
count, probe timings, memory estimate, cache key/fresh marker and fallback
reason in run provenance. The timing itself is hardware-dependent; the
resolved particle count is frozen in the run snapshot's effective
`settings_summary` and `metadata.tuning` for reproducibility, while requested
settings remain in `settings.json`/`provenance.settings`.

Tuning budgets are separate and reported in `resolution.probe_budgets`:
`auto_probe_seconds` bounds the particle probe, while CUDA kernel block
auto-tuning uses the larger per-family `TritonProbePolicy` budgets (30 s
candidate timeout, 120 s family budget by default, across geometry/restraints
plus intensity families). The estimate UI must not present `auto_probe_seconds`
as an overall upper bound when CUDA kernel block auto modes are enabled.

### 1.8 Validation plan

1. **Standalone probe tool** under `tests/tools/` using repo-owned
   Famotidine/Verapamil examples on the RTX 2060: reproduce the 10k/20k
   throughput observation, compare predicted vs measured full-iteration time,
   and map the memory ceiling.
2. **Quality validation:** compare fixed 5k/10k/20k/40k populations against
   auto-selected counts on repo-owned examples and local-only benchmark
   datasets; measure time to relative χ² milestones, solve rate and final χ²,
   not only particles/s. Maximum throughput does not automatically mean
   fastest time-to-solution.
3. **Tests:** synthetic throughput/memory curves for plateau and time-budget
   selection; cache-key invalidation; OOM reduction/fallback; CPU/no-GPU
   fallback; manual mode remains bit-for-bit unchanged; GPU timing tests are
   optional and tolerance-based, never asserting exact timings.
4. **Staged rollout:** probe/characterisation → cache + selection API + UI
   estimate → opt-in auto population → optional chunking only after
   separability/global-reduction validation → decide whether any mode becomes
   default.

### 1.9 Open decisions

- Objective: maximise particles/s, fit a per-iteration time budget, or
  minimise time-to-quality target?
- Does auto mode change only an internal batch or also PSO population?
  (Recommended: batch first; population explicit opt-in.)
- Default memory safety fraction and maximum-particle policy.
- Whether probing runs automatically on launch or only from an explicit
  “Estimate throughput” action (recommended: explicit preflight with cache).
- Multi-GPU handling: postpone until single-device calibration is validated;
  then tune per device and validate `particle_division`.
- Relationship to Triton block-size auto-tuning: keep separate initially; both
  affect throughput and joint tuning expands the search space and noise.

---

## Part 2 — Triton kernel block-size auto-tuning

### 2.1 Current behaviour

- **Fused geometry/restraint/ZM kernels:** `RunSettings.backend.triton_block_s`
  controls the sample block size (default 128). It can be set through
  `GALLOP_TRITON_BLOCK_S`, the UI’s Expert → Backend section, or settings JSON.
- **Intensity Triton kernels:** these use hardcoded block constants in
  `src/gallop/core/backends/intensities_triton.py` (`BLOCK_S_FB`,
  `BLOCK_R_FB`, etc.). `configure_kernel_options()` exists only for
  benchmark/test scripts in a process and is not automatically invoked by a
  run.
- `compile_mode` only selects `default` or `reduce-overhead` for
  `torch.compile`; it does not tune the custom Triton block sizes and is not
  `max-autotune`.
- `triton_block_s` is applied to geometry/restraint/ZM kernels, but the
  intensity kernel block sizes are separate and currently fixed for
  fast-trig versus accurate-trig paths.

So on new hardware, users currently have to benchmark and set
`triton_block_s` manually, and the intensity tile sizes would still need code
changes if they want to tune them.

### 2.2 Candidate approaches if auto-tuning is added

The cleanest approaches to evaluate:

1. Use Triton `@triton.autotune` on the custom kernels with a small config
   space for the relevant block dimensions, keyed by shape/topology and GPU
   compute capability.
2. First-run tuning cache: benchmark a few candidate block sizes once per
   `(GPU name, compute capability, Triton version, kernel shape bucket)`,
   cache the winner under the workspace, and reuse it for subsequent runs.
3. Expose an **Auto** option in `backend.triton_block_s` / intensity blocks,
   with an explicit override for users who want a fixed value. If tuning fails
   or times out, fall back to the tested defaults.
4. Keep tuning out of timed runs, or perform it during run preparation with a
   clear log message; otherwise the first run on a new GPU looks much slower.

`torch.compile(mode="max-autotune")` could also be explored for the compiled
paths, but that tunes Inductor-generated kernels, not the hand-written Triton
kernels.

### 2.3 Proposed implementation outline

1. **Inventory and parametrise kernels:** identify the block dimensions in
   geometry, restraint, ZM and intensity kernels (fast-trig and accurate-trig
   paths) and make them explicit kernel parameters while preserving the
   default constants.
2. **Probe grid and key:** small candidate grid per kernel family; cache key
   includes GPU name/compute capability, Triton/Torch versions, kernel
   identity/version, shape/topology bucket and dtype/fast-trig mode.
3. **Warm-up and timing protocol:** compile/warm candidate configs outside
   timed steps, use synchronisation and medians, handle compilation timeouts
   or failures, and fall back to validated defaults.
4. **Configuration/UI:** `Auto` option plus manual override in backend
   settings; show resolved per-kernel block sizes, source (default/cached/
   probed) and timing/provenance in diagnostics/manifest.
5. **Validation:** kernel-level accuracy gates remain unchanged (reference-vs-
   fused tolerances and weighted gradients); GPU timing tests are
   tolerance-based/optional; keep CPU/reference path unaffected.
6. **Interaction with compile:** treat custom Triton tuner separately from
   `torch.compile`; only evaluate `max-autotune` as a separate experiment for
   Inductor paths after the custom Triton tuner is measured.

---

## Relationship between the two tuning layers

- Both need a safe probe protocol, a persistent cache keyed by hardware/runtime/
  shape, fallback behaviour and run provenance.
- Tune them separately first:
  - particle/batch tuning changes the amount of work per call;
  - Triton block tuning changes the per-call kernel schedule.
- After both are characterised independently, evaluate joint tuning only if
  measurements show a material interaction worth the extra probe cost.
- Neither should be included in timed optimisation iterations or silently
  alter scientific settings. Triton block auto modes now default to Auto with
  tested-default fallback on unsupported hardware; particle auto population
  is now the default population mode with manual override.
