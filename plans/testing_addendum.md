# GALLOP — Testing plan addendum (post-HANDOVER delta)

**Status.** Addendum to `testing_plan.md`. The base plan stands: three layers
(A/B/C), oracle strategy, fixture rules, `strict=True` xfail mechanics, UI-as-
additive-Phase-6. This document records only what the performance work changes,
adds, or contradicts. Where it conflicts with the base plan, this addendum wins
and the base-plan section is named explicitly.

**Provenance note.** Several base-plan corrections already came from the
adversarial audit and `sg_oracle_probe.py` (Appendix D/E). The delta below
comes instead from reading the performance code as committed
(`intensities_triton.py`, `zm_to_cart_triton.py`, the three dispatchers,
`get_chisqd`'s fused pipeline) plus HANDOVER's verification tables.

---

## A.1 Contradiction to resolve before any SG-branch test is deleted

Base plan §4.2.1 + INT-3a–c: 20 of 22 branches verify against the fallback;
SG 5 leaks absences (D20); SG 88 and SG 148 disagree on allowed reflections
(D21/D22). HANDOVER §4: the fused kernel agrees with **all 22** branches
(forward ≤1.1e-4, grads ≤3.2e-6). Both claims are recorded honestly; at least
one mask, tolerance, or setting differs (prime suspect: the probe's
allowed-mask derivation vs the kernel comparison's reflection set, and the
rhombohedral-vs-hexagonal SG 148 setting). **No branch is touched until the
Phase 1 reconciliation writes per-SG verdicts.** The INT-3 pins stay exactly
as specified; a new tool, `tests/tools/reconcile_sg.py`, owns the verdicts and
fails loudly on any SG whose status is neither "verified equal" nor
"adjudicated, see D20/D21/D22".

**Phase 1.4 evidence status (worktree):** the branch-vs-fallback probe
(pinned `GALLOP_COMPILE_INTENSITIES=0`) and a temporary fused-vs-branch
comparison were run: 19 branches are `verified_equal`; SG 5/88/148 remain
pending maintainer adjudication (D20/D21/D22), with their current behaviour
pinned as INT-3a–c in `tests/core/test_intensities.py`. The current probes do
not reproduce HANDOVER §4's "22/22" branch-agreement claim (SG 88/148 disagree
on allowed reflections; the fused kernel matches the generic fallback for all
22). The temporary audit scripts/results were removed on maintainer request;
`tests/tools/sg_oracle_probe.py` and `tests/tools/reconcile_sg.py` remain for
reproduction/gating.

## A.2 Markers: split `gpu` from `triton`

Base plan §5.2's single `gpu` marker conflates three distinct requirements
that skip independently:

```toml
markers = [
    # ... existing markers unchanged ...
    "cuda: requires a CUDA device (auto-skipped when absent)",
    "triton: requires the triton package AND a CUDA device (auto-skipped when absent)",
]
```

`gpu` is retained as an alias for `cuda` so existing IDs need no edits; every
new fused-path test is marked `triton` (never bare `gpu`). `conftest.py`
skips `triton` when `importlib.util.find_spec("triton")` is None **or** CUDA is
absent, and records the skip reason. Rationale: the reference path must be
exercisable on a CUDA machine without Triton (that's the whole fallback
story), and CI's CPU job must collect — not error on — the full suite.

## A.3 Banned and mandatory assertion policies

1. **Unweighted gradient checks are banned.** HANDOVER's acentric backward bug
   (incoming `grad_out` ignored) passed a `.sum()` check and died only under a
   non-uniform gradient. Every gradient test in the suite — ported or new —
   supplies a non-uniform `grad_out` (e.g. seeded random + a zero row + a
   negative row). A lint-style review checklist in `tests/README.md` names this
   explicitly.
2. **No bitwise cross-path/cross-device equality, no trajectory equality.**
   Base plan §4.3 tolerances stand and are extended per quantity in
   `target_architecture.md` §10. Long-run `minimise` tests assert improvement
   over seeds (distributions), never trajectory match — HANDOVER §4 shows
   per-call float32 agreement coexisting with percent-level trajectory
   divergence, which is expected chaos. **CUDA is non-deterministic** (reduction
   and GEMM ordering vary across runs/devices): golden fixtures are stored per
   backend with full device/version metadata and are always compared with the
   §10 tolerances, never bitwise across devices or across runs. The only
   bitwise assertions are pure layout permutations (DT-3) and exact reorderings
   on identical inputs. Any ranking gate (best-50) requires the score gap across
   the rank boundary to exceed the tolerance; otherwise compare as a set.
   Fixture capture is small-N and memory-light, so it can run alongside other
   GPU work.
3. **Best-50 ranking preservation** joins the χ²-identity test: relative
   agreement ≤1e-6 **and** identical top-50 particle ranking (the quantity the
   optimiser actually consumes), asserted only where the rank-boundary gap
   exceeds the tolerance (ties within tolerance are compared as a set).

4. **Docstrings, typing and self-contained domain language.** Every function
   and method — including tests, fixtures, helpers, and nested functions — has
   a substantive docstring and full parameter and return type annotations
   (`-> None` where nothing is returned; precise domain types where practical,
   `typing.Any`/`collections.abc.Callable` only when genuinely dynamic). New
   code is annotated as written; existing active code is backfilled. Code,
   tests, docstrings, comments, type annotations, and non-plan docs describe
   domain behaviour directly and do not use internal plan IDs or jargon
   (`T-Dn`, `Dn`, `F**`, `SW-8`, `CH-6`, `INT-3a`, `PS-6`, `DT-x`, `A.11`,
   phase/workstream numbers, "Phase N"). Plan documents keep IDs for
   coordination only; the historical `tests/tools/repro/` archive has since been removed.

## A.4 New test IDs (backend/dispatcher family, `DT-*`)

All live in `tests/core/test_backends.py` (+ extensions to existing files where noted).
Priorities follow the base-plan key (P0 = correctness-critical, CPU-cheap).

| ID | P | What to assert |
|---|---|---|
| DT-1 | P0 | Dispatcher capability matrix: every (backend × CUDA/CPU × float32/float64 × prefix-present/absent × shadowing/normal) combination routes to the documented tier. Predicate unit tests (no GPU needed) + routing tests with monkeypatched tiers. Covers the six env vars in their `Settings` form; ambient `os.environ` reads are asserted **absent** (import-time scan or grep-gate in CI). |
| DT-2 | P0 (`triton`) | Fused-vs-reference equivalence per `target_architecture.md` §10 gates: chain forward, chain weighted grads, intensity forward on allowed masks, intensity weighted grads, χ² identity + ranking, end-to-end χ²/grads, N=1/CIF path. Ported directly from the promoted tools (`tests/tools/final_bench.py`, `fallback_check.py`, `chi2_identity_check.py`) with tolerances from §10, not from the scripts' ad-hoc thresholds. |
| DT-3 | P0 | Layout round-trip: `atom_major → sample-major` conversion is exact (bitwise — it is a permute, not arithmetic) at both conversion points; restraints consume sample-major after a fused run; shapes at N=1. |
| DT-4 | P0 | Cache correctness: (a) miss count for `_static_tensors` over 200 identical calls is 1 (coset analysis never re-runs); (b) freed-and-reallocated tensors with recycled `data_ptr` cannot produce stale hits (allocate → call → delete → allocate same size → call → results differ correctly); (c) fragment-cache key includes shape/dtype/device (construct colliding-`id` shapes synthetically; today this is a hardening test, see D30). |
| DT-5 | P1 | Non-contiguous `hkl` regression: transposed-stride `hkl` through every tier gives identical intensities (this bit twice during HANDOVER). Lives in `tests/core/test_intensities.py` next to INT-7. |
| DT-6 | P1 | Announcement/logging capture: backend selection logs exactly once per process at INFO via `logging` (caplog), never `print` (assert no stdout from `gallop` imports or dispatchers — the F16 ratchet applied to the new code). |
| DT-7 | P1 | Explicit-backend errors: `backend="fused"` on CPU / float64 / shadowing input raises `ValueError` naming the unmet condition at setup, not a silent fallback. |
| DT-8 | P1 | Compile-tier behaviour: trace failure disables compile for the process and falls back (existing behaviour, now pinned); non-22-SG input never attempts compile (derives from the branch table — guards the `_COMPILED_SGS` deletion). |
| DT-9 | P2 (`slow`) | Short-run compile-cost characterisation: documents (not gates) first-call overhead (~0.4 s Triton, ~2 s inductor) so a 10-iteration test is never misread as a regression. Timing assertions, if any, are loose bounds on a pinned runner — never CI gates. |

## A.5 Modifications to existing base-plan IDs

- **INT-3 family**: unchanged until reconciliation (A.1); afterwards INT-3b/3c
  either become equality tests (fallback authoritative) or documented
  setting-variant tests with real-data fixtures (branch authoritative for an
  instrument setting). INT-3a (SG 5) keeps the allowed/forbidden split either way.
- **OL-7/OL-8 (`minimise` contract + improvement)**: parametrise over
  `{reference}` on CPU and `{reference, fused}` on CUDA; assert shapes/keys
  identically, values within §10 gates, improvement over seeds — never
  cross-backend trajectory match.
- **OL-16 (exception safety)**: extend to backend state — a mid-run exception
  must leave `ignore_H_atoms` restored (existing) **and** must not poison
  process caches (new: subsequent identical call still correct).
- **MG-1…MG-3**: add a spawn round-trip test for the new picklable
  configuration (frozen settings + module-level callbacks); caches are
  per-worker rebuilt, never pickled. References C5 + `target_architecture.md`
  §3.4.3.
- **TP-3/TP-4**: the try/except twotheta fallback and `AssertionError`s are
  superseded by `normalise_chisqd_inputs` with field-level errors; tests assert the
  new errors, and the old fallback behaviour is pinned once as
  characterisation then deleted with the code.
- **SET-4/SST-4 (schema pins)**: extend the key inventory with the new backend
  fields (§4 of the target doc) so settings-schema drift cannot silently drop
  backend selection — the exact failure mode the env-var era invites.
- **APP-3 quarantine**: the full example run is `slow+ui` from birth, excluded
  from every default invocation, with a documented CPU-only tiny-config. It
  must never gate the core suite (base plan §11.8 already intends this; this
  makes it structural: separate CI job, `allow_failure` until proven stable).

## A.6 New defect/observation rows (extend base-plan §9, do not renumber)

| ID | Location | Finding | Confidence |
|---|---|---|---|
| D30 | `zm_to_cart_triton._get_fragment` | Fragment cache keyed on tensor `id()` only — no shape/dtype/device. Safe today via keepalive, fragile under eviction + id-reuse. Harden key (DT-4c pins it) | ✅ by reading |
| D31 | `intensities.calculate_intensities` comment | Dispatcher comment claims Triton coverage of "(2 and 14)"; the kernel path is SG-agnostic (only CUDA/float32/prefix/affine gated). Stale comment, wrong onboarding | ✅ by reading |
| D32 | `intensities._COMPILED_SGS` | Second handwritten copy of the 22-branch list; must derive from the branch table, single source | ✅ by reading |
| D33 | `chisqd.get_chisqd` fused negotiation | Pipeline chosen by `try/except NotImplementedError` at every call — control flow by exception on the hot path; replace with predicate (§3.1) | ✅ by reading |
| D34 | `intensities_triton._static_tensors` key | Key omits dtype (assumes float32 prefix/affine throughout). Add dtype to key with DT-4 | ✅ by reading |
| D35 | `pyproject.toml` | `triton` absent from dependencies entirely (only transitively present via torch); CPU installs rely on lazy-import luck. Declare `cuda` extra (§8 of target doc) | ✅ by reading |
| D36 | HANDOVER §11.5 | Files list omits `gallop/optim/swarm.py` (~250 lines: PSO wrap/quat/Haar rework, three env vars) — an entire behavioural work package with no write-up and no verification section | ✅ by diff |
| D37 | SW-7/SW-8 vs PSO rework | Base-plan width/round-trip expectations (`2·n_pos + n_rot + 2·n_tor`) describe flags-off only; flags-on halves the width — parametrise per A.10.1, and treat any test asserting one width unconditionally as stale | ✅ by diff |

## A.7 Baseline policy delta (extends base-plan §4.4)

Every baseline entry gains: `backend`, `triton_version` (or `"absent"`),
`torch_version`, `cuda_arch` (`"cpu"` for the reference path or `sm_XY` for a
CUDA fused path), and `resolved_dispatcher` (the selected tier, `"reference"`
or `"fused"`). Dual-path goldens (reference + fused) are captured for
suites 2–5; suite 5 (`local.minimise`) additionally records per-seed
improvement statistics, not trajectories. The regeneration tool gains
`--backend {reference,fused,both}` and diffs are reviewed per-backend: a fused
diff against a reference golden is a category error, not a regression.

**Phase 1.2/1.3 status (implemented):** the committed fixture metadata and
`generate_baselines.py` record `backend`, `device`, `env`, `torch_version`,
`triton_version`, `cuda_arch`, `resolved_dispatcher`, seed, array shapes/dtypes,
and `identity_original_max_rel_error` (the measured identity↔original χ² margin
for fixtures that exercise the identity). The Phase 5 re-base note remains.

## A.8 Definition-of-done deltas (extends base-plan §11)

- 11.2a: `pytest -m "not cuda and not slow"` green CPU-only with both
  Streamlit **and** Triton absent; `triton`-marked tests skip with recorded
  reasons (no errors, no accidental passes).
- 11.4a: DT-2 gates green where CUDA+Triton exist; A.1 reconciliation verdicts
  recorded for all 22 SGs before Phase 8.
- 11.5a: every D30–D35 row has a pinning test or a dated deletion (D31/D32 die
  with the code they describe; the test asserts their absence — e.g. no
  `os.environ` reads in `gallop/`, no second SG list).
- Coverage: **measure, don't gate** until the core suite is green; UI package
  reported separately and never gated (base plan already intends this — held).

## A.9 Estimate note

The base plan's 9.5–13 days predate the backend surface. The DT family,
reconciliation tool, dual-path baselines, and cache/staleness tests add
~2–4 days; the SG-verdict gate may add domain-wait time (not labour).
`plan.md` §5 revises the programme total to 12–19 days accordingly. Stop-or-
continue still sits after Phases 0–3: if DT-1/DT-2/DT-4 are green on both
tiers, the rest is labour, not risk.

## A.10 PSO rework test deltas (undocumented in HANDOVER)

**A.10.1 Mode-parametrise, don't rewrite.** SW-2 (latin/uniform shapes, bounds, seed determinism), SW-7/SW-8 (representation width and round-trip), SW-9 (velocity arithmetic), SW-10 (clamping, subswarm bookkeeping) all become mode-parametrised over `{wrap,quat,haar,asu,perm} × {on,off}` plus the clamp fraction (the `new_q*` arms; leave-one-out variants `new_q10_{noasu,nohaar,noquat}`, `new_q10_min`, `wrap_q10`): **note `HAAR=0` uses an unseeded LHC** so HAAR-off arms are not paired with HAAR-on arms in baselines; the flags-off leg asserts the base plan's existing expectations unchanged; the flags-on leg asserts the new semantics (halved width, wrapped differences, tangent projection, per-DoF clamp, Haar shapes). No base-plan ID is deleted.

**A.10.2 New rows** (extend §7.9, same priority key).

| ID | P | What to assert |
|---|---|---|
| PS-1 | P0 | Angle-space round-trip: `get_position_from_dof_angles` ↔ `get_new_external_internal_angles` is identity mod period (translations mod 1, torsions mod 2π, quaternions unit); old sincos pair still round-trips exactly with flags off |
| PS-2 | P0 | Wrapped differences on hand-computed antipodal cases (translation 0.01 vs 0.99 pulls −0.02, not +0.98; torsion ±π boundary); chord representation shown vanishing on the same case as characterisation |
| PS-3 | P0 | Quaternion sign canonicalisation (dot < 0 flips reference) and tangent projection (post-update velocity ⊥ q); radial-component removal demonstrated on a crafted case |
| PS-4 | P1 | Haar init: rotation-angle histogram matches S³ analytic density; fixed seed reproduces the initial swarm bit-for-bit; documents the unseeded-LHC fix |
| PS-5 | P1 (`slow`, manual release gate) | Convergence non-regression protocol: seeds × examples, iterations-to-threshold + final best-χ², flags on vs off. Recorded, never CI-gated |

**A.10.3 Paperwork before defaults.** HANDOVER has no PSO section: require the missing write-up (measured quality effect + §11.5 file-list correction adding `gallop/optim/swarm.py`) before D38 is decided. SW baselines record PSO mode alongside backend (extends A.7). D4 (uniform-torsion range quirk) is untouched by this rework — confirm, don't assume, when parametrising SW-3.

**A.11 Profile χ² identity and permutation test deltas (post-HANDOVER §14).**

- **CH-3/CH-4 must be mode-parametrised.** A direct `calc_prof_chisqd(I, B, k, w, profile)` call has no `M,b,c,D` kwargs and therefore exercises only the *original* phylogeny; the shipped default via `get_profile_tensors` is the identity. Test both (`GALLOP_PROFILE_IDENTITY=0/1`), assert forward rel ≤ 1e-5, weighted gradients rel ≤ 1e-5 (max denom), and the top-50 ranking identical.
- **New row (CH-6).** `M,b,c,D` are derived from `B,w,obs` and cached; assert the cache is keyed on the dataset identity and cannot go stale after a tensor reallocation (same discipline as DT-4).
- **New row (PS-6).** Committed tests use **synthetic** fragments (repo-owned/synthetic data policy): `permutation.detect_groups` accepts two bit-identical copies and **rejects** copies with the same connectivity but slightly different internal geometry; `permutation_minimal_image` is bit-identical to `_minimal_image` for every structure with no identical copies; swap invariance ≤ 1e-6 in both WRAP layouts. The external-data check (selexipag accepted / D-sorbitol rejected) stays a local-only tool: `tests/tools/permutation_check.py` (CPU only).
