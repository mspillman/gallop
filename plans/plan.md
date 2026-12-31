# GALLOP — Forward Plan: modern idiomatic codebase, well tested, performance retained

**Goal.** A modern, idiomatic, well-tested GALLOP codebase that keeps the
HANDOVER performance wins (7.1–9.4× per iteration at N=10⁴ at handover, ~12.5×
cumulative after the follow-up session, ~15× after the fast-trig work
(HANDOVER §12), and a further ~3.6× end-to-end on the profile-χ² path from the
algebraic identity (§14); 11.5–14.2× at N=2×10³; peak memory 14–18× lower
end-to-end at N=10⁴ and 26–38× lower on the intensity stage alone for the
larger cases), is easier to maintain, and stays on Streamlit for now. UI
redesign / front-end swap is explicitly out of scope.

**Non-goals.** No algorithmic change (tolerance-equivalence everywhere). No
Streamlit replacement. No TPU work. No behaviour fixes smuggled inside
refactors — defects are pinned first, fixed deliberately.

**Implementation status.** All phases 0–10, pre-push hardening A1–A4/B1–B12, final gates, post-delivery adversarial audit remediation and the later browser-UI/auto-tuning/ring-tool work are complete, together with the Debye-Waller annealing Phase 1 implementation (`plans/dw_factor_annealing_plan.md`, off by default, final-DW PSO FOM baseline) and the removal of the archived `tests/tools/repro/` probe directory. The integrated state is delivered on `origin/development` (local and remote match; `refactor` matches). The browser UI is the primary UI and Streamlit has been removed. Remaining open items are only the deferred/maintainer-gated PSO work and external dataset coverage; see `plans/TODO.md` for the current status, validation snapshot and backlog.

**Status of this plan.** Supersedes the *ordering and several assumptions* of
`structure_analysis.md` (rev 3) and `testing_plan.md`, which remain the evidence
base. Companion documents: `target_architecture.md` (§0–§10 are the component
contracts; §11 holds decisions D1–D10, D38, D39, cited here as `T-Dn`) and
`testing_addendum.md` (test deltas A.1–A.10). Where this plan's phase text and a
companion disagree, the phase text governs *execution order*; the companion
governs *component contracts and test IDs*. §2.5 collects errata adopted against
the reference set. A plain `Dn` below is a defect row from `testing_plan.md` §9
or `testing_addendum.md` A.6; target-document decisions are written `T-Dn`. Read
§2 before quoting any of the documents.

---

## 1. Starting position (facts)

1. **Performance work is done but uncommitted.** `gallop/zm_to_cart_triton.py`,
   `gallop/intensities_triton.py`, `triton_kernels/` (harness) and `HANDOVER.md`
   are untracked; `zm_to_cart.py`, `intensities.py`, `chi2.py` are modified with
   originals preserved as `_reference` plus `TO REVERT` notes. Everything is
   behind env vars (`GALLOP_TRITON`, `GALLOP_TRITON_INTENSITIES`,
   `GALLOP_COMPILE_INTENSITIES`, `GALLOP_COMPILE_MODE`, `GALLOP_CHI2_IDENTITY`,
   `GALLOP_TRITON_BLOCK`). First call pays ~0.4 s Triton / ~2 s inductor
   compilation. Four new example datasets are also untracked (~20 MB: D-sorbitol
   SG 18, Ritonavir SG 19, Selexipag + CT-DMF2 SG 14) — the real acentric
   coverage HANDOVER §4 called thin — and `triton_kernels/pso_bench.py` +
   `pso_bench_results/` already hold 24 PSO runs. Both are handled in Phase 0.2.
2. **The active numerical path has changed.** `@torch.jit.script` is removed
   from the active intensity path (three-tier dispatcher: Triton → torch.compile
   → TorchScript). The single fused intensity kernel covers all space groups via
   the general P1/P-1 fallback + coset halving. χ² uses the algebraic identity.
3. **No test suite exists.** The evidence base is `triton_kernels/` harness
   scripts plus `sg_oracle_probe.py` — valuable, but not a regression suite.
4. **Known defects are catalogued** (testing plan §9 D1–D29; HANDOVER §6
   pre-existing bugs; structure findings F1–F33). None are fixed yet.
5. **A PSO rework is present and measured** (~744 changed lines in `optim/swarm.py` plus new `optim/permutation.py`: angle-space state, wrapped differences, quaternion canonicalisation + tangent projection, Haar-uniform seeded init, space-group minimal-image matching (ASU) and identical-fragment permutation assignment (PERM)). **Four** default-on flags (`WRAP/QUAT/HAAR/ASU`) plus `GALLOP_PSO_PERM` (default off). Behavioural, not numerical — handled under an improvement gate, never equivalence. HANDOVER §13: the earlier q25 clamp regressed vs baseline on sorbitol and selexipag; the clamp was the cause; the optimum so far is 0.10 turn on sorbitol. **The q10 clamp is now provisionally adopted as the library default (revisit after refactor).** Pairing caveat: only `HAAR=1` arms share initial particles (`HAAR=0` uses an unseeded LHC).
6. **A follow-up kernel session landed** (HANDOVER §11): quat→R→L fusion, rigid-body kernels, atom-major unification, centric-B elimination — ~12.5× cumulative at N=10⁴. Its re-ranked opportunity list (§11.7: intensity ~70% of loop, syncs ~2%, ZM glue launch-bound) replaces §10's. Fast-trig (§12) lifts this to ~15× at N=10⁴; the profile-χ² algebraic identity (§14) adds a further ~3.6× end-to-end on the profile path.

## 2. How HANDOVER changes the other two documents

### 2.1 Constraints from structure_analysis that are now dissolved or stale

| ID | Was | Now |
|---|---|---|
| C2 (TorchScript type constraints shape the design) | Load-bearing; justified §6.6 boundary split | **Legacy-path only.** Active path is Triton / torch.compile. Keep the boundary-split *idea* (human types outside, compiler-friendly args inside) but re-target it at the Triton edge, not TorchScript. Phase 4 must be rewritten, not just executed. |
| C3 (registry cannot be called from inside JIT) | Forced Phase 7 dispatch-outside-JIT design | **Moot for intensities.** One kernel covers all SGs; per-SG dispatch is gone. Registry is still right for *parsers* (F19), not for SG kernels. |
| F20 / Phase 7 (22-branch refactor with per-branch references) | Highest-risk phase, precondition F33 | **Do not execute as written.** HANDOVER explicitly built, validated, then *rejected* per-SG kernels (three transcription bugs, slower than the halved fallback). Phase 7 becomes "consolidate on the fused fallback, retire the 22 branches as dead code behind a flag" — see §5 Phase 8. |
| F25 (prefix build cost) | Phase 9 vectorise/cache | Still open (HANDOVER did not touch it), but **demoted**: the memory-roofline win is already banked. Remaining quantified items are device syncs (~0.1 ms/iter, ~2%) and the slicing/`cat` glue (~1 ms, launch-bound); the quat→R→L remainder is done (§11). Intensity (~70% of loop) is bandwidth/instruction-bound before fast trig (HANDOVER §13.4 corrected the earlier SFU label — compiled PTX had zero MUFU ops; fast trig then adds SFU ops) — further gains there are algorithmic or fast-math-with-revalidation. Fast-math trig is now scheduled as the Phase 1.6 probe (below); CUDA graphs, reflection reduction and phase factorisation are explicitly backlogged behind it. |
| C1 (`**`-unpacking blocks ChisqdInputs) | Dissolved by hard break | Still dissolved; unaffected. |

### 2.2 New architectural debt HANDOVER introduces (structure_analysis predates it)

1. **Triton is now a load-bearing dependency with no packaging story.**
   CPU-only install, missing `triton`, non-CUDA device, and small-N/odd-shape
   inputs must all fall back cleanly. `ChisqdInputs`/device-policy work must
   include the Triton edge from day one.
2. **Three-tier dispatch is new maintenance surface** (Triton → compile →
   script) plus per-process stdout announcements (a fresh F16 violation) and
   env-var controls that bypass the planned typed `RunSettings`. Either the env
   vars die (folded into `RunSettings` + `RunRequest`) or they become the
   documented backend selector — not both, and not ambient.
3. **`data_ptr`-keyed LRU caches** (coset analysis, transposed prefix) are
   correct only with the held-reference + bounded-LRU discipline. That argument
   must become a test, not a paragraph.
4. **Multiprocessing/pickle story is unverified** for the new objects (C5
   assumed pydantic/dataclasses are fine; Triton autograd closures and cached
   tensors crossing `spawn` are not covered).
5. **Non-contiguous `hkl`** bit twice during HANDOVER. It becomes a permanent
   regression test, plus a normalisation contract at the tensor boundary.

### 2.3 What HANDOVER changes about the testing plan

1. **INT-3's "20 of 22" framing conflicts with HANDOVER's "22/22" claim.**
   The probe compared branches against the fallback on *allowed* reflections and
   found SG 88 / SG 148 genuine disagreements + SG 5 absence leakage; HANDOVER
   compared the *fused kernel* against branches and reports agreement ≤1.1e-4.
   Both can be true only under different masks/tolerances/settings. Reconciliation
   is a Phase 1 task (§5); until then both pins stay, and no branch is deleted.
2. **Equivalence testing must be per-path, not single-golden.** Every numeric
   baseline needs the backend recorded (reference / fused / compile) and the
   comparison must be tolerance + ranking (best-50 identical per HANDOVER §3.3),
   never bitwise across paths or devices. Trajectory divergence over hundreds of
   iterations is expected chaos — assert convergence *distributions*, not
   trajectories.
3. **HANDOVER's hard-won lesson becomes a test rule: weighted-gradient checks
   only.** The unweighted `.sum()` check passed while the acentric backward was
   wrong (incoming `gt` ignored). Every gradient test supplies a non-uniform
   `grad_out`.
4. **Harness promotion is now Phase 1, not an afterthought.**
   `triton_kernels/{fallback_check,final_bench,chi2_identity_check,minimise_check,inner_loop_breakdown}`
   + `sg_oracle_probe.py` become `tests/tools/` + the first equivalence tests.
   Env-var matrix, N=1/CIF path, cache-correctness, and non-contiguous-`hkl`
   tests are added (§5).
5. **Timing methodology constrains CI.** Fresh-process, median-of-N, real-size
   (N=10⁴) benchmarking stays out of CI; CI asserts correctness + structure.
   Perf assertions (if any) are loose smoke bounds on a pinned runner, not gates.

### 2.4 The PSO rework is a second, undocumented, behavioural work package

- **Not covered by HANDOVER.** §11.5's file list omits `optim/swarm.py`; no section measures its quality effect or verifies it. The missing write-up is a Phase 1 task, not optional paperwork: without measured iterations-to-threshold and final-χ² comparisons, the defaults cannot be accepted.
- **Breaks the equivalence rule by design.** Angle-space state, wrapped pulls, quat canonicalisation, and Haar init change optimisation trajectories beyond float noise. Rule for this package only: improvement-or-parity across seeds, old behaviour one flag away for one release (target §1 amendment, §10 contract, T-D38).
- **Test impact.** SW-2/7/8/9/10 become mode-parametrised; PS-1…PS-5 added (addendum A.10); SW baselines record PSO mode. The `os.environ` reads in swarm join the backend flags in the Phase 5 config fold-in (target §4, §8).
- **`uv.lock` moved CUDA 11→12** while `pyproject.toml` still pins a cu118 index for win32 — reconcile in Phase 3 (T-D39); see §2.5 for why this is a pin-policy item, not a lock mismatch.

### 2.5 Errata in the reference documents (adopted)

1. **F33's space groups are wrong; its conclusion stands.** The packaged
   examples are SG 2 (Verapamil) and SG 14 (Famotidine): `Famotidine.sdi` reads
   `SpaceGroup 64 14:b1 P 1 21/c 1`, and `files/dash.py` parses the *setting*
   field (`line[2].split(":")[0]`), not DASH's internal number. Of the 22
   branches, 20 still lack reference data. HANDOVER's "SG 14" is correct.
2. **`triton` is not absent from `uv.lock`.** It is present at 3.3.1 (Linux
   x86_64, cp311–cp313) as a torch 2.7.1 dependency; what is missing is the
   explicit declaration in `pyproject.toml` and a Windows entry
   (`triton-windows`, zero occurrences in the lock). The Phase 3 fix stands
   unchanged; only the premise is corrected.
3. **The Triton pin rationale needs verification, not assertion.** target §8
   claims "post-3.3 triton drops older archs (upgrading removes hardware)".
   Upstream history is mixed (MMAv1 deprecated with an FMA fallback for compute
   capability < 8.0; a later PR restores Turing MMA). The 3.3 line remains the
   *validated* combination (dev venv: torch 2.7.1 + triton 3.3.1, RTX 2060
   sm_75), so pin it — but Phase 3 must check the release notes for the version
   under consideration and record the reason in the pin comment.
4. **T-D39 overstates the lock mismatch.** The lock already carries both
   resolutions by marker: `torch 2.7.1+cu118` for win32 via the explicit
   `pytorch-cu118` index, and `torch 2.7.1` with cu12 dependencies elsewhere.
   The open item is the *pin policy statement* for `torch`/`triton` (which are
   not pinned in `pyproject.toml` today), not a lock reconciliation.
5. **`triton_kernels/README.md` is stale.** It still documents SG 2/SG 14-only
   intensity kernels and a "known gap" where SG 14 loses to inductor — both
   superseded by the single general kernel and HANDOVER §11. Phase 1 rewrites
   it (or marks it historical) before promoting the directory.
6. **target §4's "existing workflows keep working" is superseded for env names.**
   Principle 1 (hard break) and the Phase 5 text below **delete** the legacy
   `GALLOP_*` names rather than aliasing them; pydantic-settings still reads the
   `GALLOP_` prefix for the *new* fields (`GALLOP_BACKEND`, …), and the Phase 9
   migration table maps old→new.
7. **The runtime codegen writers are dead code, not reference-path companions.**
   `zm_to_cart_writer` / `unrolled_module_writer` (defined twice each,
   `zm_to_cart.py:272/313` and `:402/443`) are never called anywhere in the
   package; nothing imports or executes `unrolled.py`, and the reference path
   (`_get_asymmetric_coords_reference`) calls the generic `zm_to_cart` /
   `get_rotation_matrices` / `rotate_and_translate` functions directly. target
   §2's "stay in `core/geometry.py` as the reference path's companions" is
   therefore wrong: they should be deleted, not reduced to one copy (Phase 4/7).
8. **target §0.3's compile-tier description is device-blind.** `_COMPILED_SGS`
   is not gated on CUDA, so on a CPU-only machine the intensity fallback order
   is `torch.compile` (22 branch SGs, ~2 s tracing) → TorchScript. The Phase 8
   T-D5 measurement must therefore cover CPU as well as non-Triton CUDA.
9. **target §4's `chisqd_form` switch is dropped.** The algebraic identity is
   canonical, with no runtime alternative: the original formulation's numbers
   are frozen in Phase 1 fixtures instead of a one-release oracle field in
   `RunSettings`. Same principle for the ITA branches (Phase 8).

## 3. Critique of the reference documents (learnings adopted)

**HANDOVER — good.** Fresh-process CUDA-event methodology with warmup/medians;
ratios over absolutes on a shared GPU; each optimisation independently
revertible; rejected-options log (`torch.compile` on the chain at 0.54×,
general 22-SG table dropped after three transcription bugs, cudagraph failure)
that stops future rework; honest non-verification list (no tests, trajectory
divergence, thin acentric real-data coverage); host-overhead honesty (coset
re-analysis masked the halving win until cached).

**HANDOVER — bad / unjustified.** Uncommitted work (`git clean -fd` destroys
it); "22/22" agreement stated without the masks/tolerances needed to reconcile
with the probe's SG 88/148 findings; `data_ptr` cache safety argued, not
tested; stdout dispatch announcements reintroduce the `print`-as-logging the
other docs condemn; three-tier fallback dispatcher is the most complex new code
and has the thinnest verification (N=1 path: one number); short-run compile
cost noted but not carried into any test/UX consequence; device-sync and
quaternion-remainder follow-ups are ranked but unmeasured against the new
baseline.

**structure_analysis — good.** Evidence-indexed findings with severities revised
after audit (F7 retraction, F31 broken README, F32 pickle boundary, F33
coverage gap all real); hard-break honesty about multi-week cost; principles
that survive HANDOVER (pydantic at edges only, one orchestrator, registries for
parsers, explicit data, tolerance verification, `extra="forbid"` split of
`RunSettings`/`UIState`); `import-linter` to make the dependency rule a test.

**structure_analysis — bad / unjustified.** §6.6/Phase 4/Phase 7 are stale per
§2.1 (written for a TorchScript world); "jaxtyping+beartype always on, including
production" is asserted without the measurement Phase 9 merely promises —
make it conditional on that measurement; `NewType` degree/radian markers are
low-value ceremony versus the live bug classes (attribute-name mismatches D7,
index-block conventions TP-1, CWD dependence D12); rename-first ordering is
right for a pure move but now drags Triton files + dispatchers + caches into
the "mechanical" commit — baseline and commit must come first (§5 Phase 0);
effort framing omits the Triton-maintenance burden (Triton version pinning,
arch-specific autotune, CPU-fallback CI).

**testing_plan — good.** Three layers (characterisation / oracle / smoke);
oracles per domain with the symmetry-fallback as highest value; `strict=True`
xfail mechanics so fixes flip to unexpected-pass; synthetic fixtures for
missing formats; CWD/pickle/JIT-aware fixture rules; UI scope correctly
demoted to additive Phase 6 with pure-function tests (SET-4/SST-4) as the only
load-bearing UI items; probe-backed INT-3a–c instead of assumed 22/22.

**testing_plan — bad / unjustified.** ~150 test IDs at 9.5–13 days is
optimistic — fixture synthesis (GSAS/TOPAS/SHELX/CIF/MDB) plus baseline diff
review alone can consume that; over-cataloguing risks a never-finishing
programme (this plan slices a shippable core first, §5); `gpu` marker conflates
"needs CUDA" with "needs Triton" — split them; no dispatcher/env-var-matrix,
cache, N=1, non-contiguous-input, or announcement-capture tests; AppTest
coverage (APP-3 full example run) will be slow/flaky enough to need quarantine
from day one; coverage-gate question (§12.7) should default to *measure, don't
gate* until the core suite is green.

**target_architecture.md — good.** Grounds the design in the code as inspected
(§0), specifies the backend edge (Backend enum, capability predicates, explicit
vs `auto` failure semantics), and converts the new debt (env vars, dual layouts,
`data_ptr` caches, intake) into named components and tests. **Gaps.** Its T-D5
(keep the `compile` intensities tier?) is ordered *after* the phase that removes
that tier's body; §0.7's `uv.lock` claim and §8's Triton-pin rationale are
corrected in §2.5; T-D39's cu11→cu12 framing reads a lock that already resolves
both platforms by marker.

**testing_addendum.md — good.** The `cuda`/`triton` marker split, the
weighted-gradient ban, best-50 ranking, baseline metadata, and the DT family
convert HANDOVER's lessons into test policy; A.10 correctly quarantines PSO as
improvement-gated. **Gaps.** DT-9 is not carried into the dispatch schedule;
DT-4c asserts the cache keys are already hardened in Phase 2 while the phase
plan schedules the hardening in Phase 7 (resolved in the revised sheet); and the
PSO release gate is under-powered relative to the evidence already present in
`tests/tools/pso_bench_results/`.

## 4. Target deltas (vs structure_analysis §6)

1. **Backends, not branches.** `core/intensities.py` and `core/geometry.py`
   expose one semantic function each with a `Backend` selector
   (`fused | compile | reference`, default `auto`: fused where the capability
   predicate holds, else the next tier). Explicit `fused` on incapable input is
   a hard `BackendUnavailableError(ValueError)`, never a silent fallback.
   `core/backends/selector.py` owns the enum, the capability predicates (they
   replace the `Unsupported` control flow) and the `auto` resolution order;
   `core/backends/__init__.py` only re-exports the public backend interface, and
   `core/backends/` is the only package that imports Triton. The 22 ITA branches survive only as
   `reference` oracles behind the flag until §5 Phase 8 retires them (whose
   disposition must also resolve T-D5). Triton is an *optional* dependency:
   `import gallop` never requires it; absence logs once (via `logging`, not
   `print`) and falls back.
2. **Env vars fold into config.** Backend selection, block sizes, and compile
   mode become `RunSettings` fields (env-prefixed, e.g. `GALLOP_BACKEND`),
   validated by pydantic, converted once in `api/` to a frozen
   `optim.settings.Settings`. The current ambient env reads die in Phase 5.
   Legacy names (`GALLOP_TRITON`, `GALLOP_TRITON_INTENSITIES`,
   `GALLOP_COMPILE_INTENSITIES`, `GALLOP_COMPILE_MODE`, `GALLOP_CHI2_IDENTITY`,
   `GALLOP_TRITON_BLOCK`, `GALLOP_PSO_*`) are **deleted, not aliased** (hard
   break, Principle 1); the Phase 9 migration table maps old→new. Note
   `GALLOP_TRITON_BLOCK` is read at *import* time today, so the frozen
   `Settings` must carry the block size into the kernel call as an argument.
3. **Tensor boundary contract (additive to ChisqdInputs).** Inputs are
   normalised once: contiguous `hkl`, documented dtypes/shapes (`jaxtyping` on
   wrappers, never inside compiled kernels), single `resolve_device()`, no
   `torch.device(...)` ad hoc. Cache keys, bounds, and invalidation rules are
   documented on the function, not in HANDOVER prose.
4. **Orchestration owns the loop; backends stay dumb.** `api.Runner` (with
   `multigpu` as a backend) selects the backend, holds the cache lifetimes, and
   routes progress through a `reporter` callback. Kernels never print, never
   read env, never touch the filesystem.
5. **Streamlit stays, but behind the seam.** No app refactor beyond what
   `RunSettings`/`UIState` split and lazy-import packaging require. The 15-tuple
   `get_files` contract gets pinned by one test (SFL-1) and nothing else in the
   UI is allowed to block the core.
6. **Two numerical tiers, real signatures.** The end state is eager PyTorch
   reference (CPU) plus the Triton fused kernels (CUDA); `torch.jit` is gone
   from `gallop/`, and the semantic functions take typed keyword arguments
   (`ChisqdInputs` + explicit `backend`/`layout`) with no `*args/**kwargs`
   dispatchers. The `compile` tier survives only if the Phase 8 T-D5
   measurement justifies it. Retired one-release oracles (the χ² identity's
   original formulation, the ITA branches) are replaced by Phase 1 fixtures,
   not by shipping code kept for a release.

## 5. Phased plan

> Rule for every phase: tolerance-equivalence against the Phase 0–1 baseline,
> typing ratchet honoured in-phase, no defect fixed without its pin going green
> first (as unexpected-pass) — then the fix and pin removal land together.

### Phase 0 — Commit and stabilise (0.5 day + 0.2 hygiene)

**0.2 Repo/data hygiene (first, or with the commit).** **Decided:** example
data policy is **repo-owned data only** — the four external datasets
(~20 MB: D-sorbitol SG 18, Ritonavir SG 19, Selexipag SG 14, CT-DMF2 SG 14)
are not committed or packaged; they are `.gitignore`d and were removed from
branch history. `tests/data/README.md` records the policy. Fix `.gitignore`
(the blanket `*.cif` blocks CIF fixtures → add `!tests/data/**/*.cif`; add
`.pi/`). Agree the `triton_kernels/` inventory (keep→`tests/tools/`,
archive/repro, delete — including `pso_bench.py` and `pso_bench_results/`,
and the README rewrite).
**Then** commit everything: new Triton files, modified dispatchers,
`triton_kernels/`, the example data per policy, `HANDOVER.md`, probe scripts.
Tag `pre-refactor-perf`. Fix version drift (F26) and single-source the version.
No semantics change.
*Exit:* clean `git status`; recorded data policy + harness inventory; `import
gallop` on CPU and CUDA; dispatcher announcements visible once per process
(last time they use `print`).

**Outcome (done in worktree `refactor`).** **Data policy: repo-owned data
only.** The four external datasets (D-sorbitol, Ritonavir, Selexipag,
CT-DMF2) and the reference CIFs were removed from the branch history and
`.gitignore`d — nothing derived from non-repo data is committed or packaged;
F33 stays open (only SG 2/14 packaged). `tests/data/README.md` records the
policy; `.gitignore` has `!tests/data/**/*.cif` and trailing newline.
`package-data` recursive (`example_data/**/*`); `tests*`/`triton_kernels*`
excluded from the wheel; `triton_kernels/pso_bench_results/` tracked (no
longer ignored), Langevin result dirs kept as tracked archive; harness
inventory = 19 keep→promote, 24 repro/archive, 0 delete (`triton_zm.py` was archived with its dependent harnesses; corrected in 1.1; the archive was later removed as unmaintained).
Version single-sourced in `gallop.__version__ = 0.1.13` via setuptools
`dynamic` (F26); `gallop/reset.py` deleted (runtime-generated `pkill` helper,
not source).

### Phase 1 — Dual-path numerical baseline + oracle reconciliation (2–3 days + 0.5–1 day for the 1.6 probe)

**1.1 outcome (done in worktree `refactor`).** Harness promoted from
`triton_kernels/` to `tests/tools/`: 19 scripts + `pso_bench_results/` +
`fast_trig_matrix_results.json` + `sg_oracle_probe.py`; 24 archived under
`tests/tools/repro/` (later removed; incl. the superseded `triton_zm.py` prototype with its
three dependent harnesses — `test_triton_zm.py` was promoted in the original
inventory, but it imports `triton_zm`); `tests/tools/README.md` rewritten;
`tests/tools/reconcile_sg.py` skeleton fails loudly (exit 1) on the 22
unadjudicated branches. Repo-root resolution fixed for the new depth and the
venue's editable install; absolute `/home/mark/...` data paths removed. CPU
tools pass from the new home; N=128 Triton checks pass (no impact on the
running PSO batch).

Promote the curated `triton_kernels/` harness + `sg_oracle_probe.py` to
`tests/tools/` using the inventory agreed in Phase 0.2 (keep→tools,
archive/repro, delete), and rewrite `triton_kernels/README.md` (stale: it still
documents the retired SG 2/14 kernels and an obsolete SG 14 "known gap", §2.5).
Capture golden fixtures **per backend** (reference + fused) with metadata: git
SHA, seed, dtype, device, backend, env matrix, Triton/torch versions, reflection
subset. **Fixture layout contract:** large numeric arrays in
`tests/fixtures/*.npz`; small scalars/metadata in `tests/baselines/*.json`
(testing_plan §4.4 policy); synthetic parser inputs under `tests/data/`.
**Capture does not wait for the card to be idle:** use small N (≤ ~256
particles), repo-owned Verapamil/Famotidine or synthetic inputs, no timing
runs, and stay well inside free VRAM so it can run beside the PSO batch.
**CUDA is non-deterministic** — fixtures are per-backend tolerance references,
never bitwise across devices/runs (bitwise only for pure layout reorderings,
DT-3); ranking gates require a rank-boundary gap above tolerance. Test files
mirror `src/gallop/` (`tests/core/test_chisqd.py`, `tests/optim/test_swarm.py`,
`tests/io/test_dash.py`, …); the repo-root `src/` layout and the mirrored
`tests/` tree are adopted (target §2); the Phase 4 layout commit moves the
package to `src/gallop/`, while the Phase 2 scaffold creates the test tree
already mirroring it.
Include: per-iteration χ² + gradient norms (fixed CPU seed, small N), final
intensities, best external/internal, CIF coordinates, χ²-identity ranking
check, N=1/CIF path, non-contiguous-`hkl` case. Reconcile probe vs HANDOVER on
SG 5/88/148 with recorded masks and tolerances (include a per-SG fused-vs-branch comparison and pin `GALLOP_COMPILE_INTENSITIES=0` in the probe); the outcome is a written verdict
per SG (authoritative branch or authoritative fallback) before any branch is
touched. Write the missing PSO HANDOVER section (measured quality effect;
correct the §11.5 file list) and run the convergence non-regression protocol
(target §10) as the T-D38 input.
*Exit:* `tests/fixtures/*.npz` + `tests/baselines/*.json` + comparison harness;
SG verdicts recorded; tolerances (rtol/atol per quantity) written down;
trajectory-divergence non-criterion documented.

**1.6 Fast-trig probe — DONE, ADOPTED (ran after the sorbitol PSO matrix and
before the selexipag matrix).** The intensity stage is ~70% of the loop and
bandwidth/instruction-bound before fast trig (HANDOVER §13.4 corrected the earlier
SFU label), so it is the one place where a cheap numerical
approximation can buy a lot. Replace the accurate libdevice `cos`/`sin` in
`gallop/intensities_triton.py` (forward *and* backward) with
`libdevice.fast_cosf`/`fast_sinf`, after explicitly reducing the phase to
`[-π, π]` — the fast intrinsics are only accurate over a reduced range. Gate
behind `GALLOP_TRITON_FAST_TRIG` (default off until validated). Triton 3.3.1
exposes both intrinsics and sm_75 supports them, so this needs no new hardware.
This is the one sanctioned numerical-approximation probe: it is gated on the
existing target §10 contract, not a new one, and any relaxation of the
end-to-end χ² 1e-6 gate needs maintainer sign-off. Validate on all four datasets
(centric and acentric) with weighted gradients and the N=1/CIF path; re-sweep
the intensity block sizes, since the optimum may move once trig is cheap. The
ZM→Cart chain also uses `cos`/`sin` per atom, but the count is
~`n_samples × n_atoms` versus `n_samples × n_refl × n_atoms` in the intensity
stage (~1% of the trig work) and the chain is latency-bound, so the probe does
not extend there unless the intensity result is surprising. Report gradient
error with both the `max|ref|` denominator (the established `final_bench`/§10
convention) and the mean-`|ref|` denominator; the two differ by ~2–4× and the
choice must be explicit in the verdict.
Adopt only if the intensity forward/weighted-gradient gates hold and the
intensity stage improves by ≥10% at N=10⁴ on fresh-process medians; then
default the flag on and run the selexipag matrix with it. If it fails, keep the
flag off, record the negative result, and run selexipag on the baseline. This
is deliberately before the selexipag matrix: a validated gain makes 40
iterations of the much slower selexipag benchmark materially cheaper.
*Result (adopted).* All gates held at N=10⁴, **including end-to-end χ² at
2.5e-7–4.2e-7** against the existing 1e-6 gate, so no gate relaxation was
needed. Shipped end-to-end: **1.29× (Verapamil), 1.33× (Famotidine), 1.92×
(D-sorbitol), 2.09× (Ritonavir)**; intensity fwd+bwd 1.54–2.41×. **Attribution
correction** (four-config experiment, `fast_trig_matrix.py`): the block
re-tune is *not* independently good — with accurate trig it costs 30 % on
acentric groups (0.70×) and gains only 23–26 % on centric ones — so block
sizes now follow the trig path (`BLOCK_S_FB_ACC = 32` when `FAST_TRIG=0`);
without that, `GALLOP_TRITON_FAST_TRIG=0` would be a performance regression,
not a revert. Both gradient denominators are reported (`max|ref|` is the §10
convention; `mean|ref|` is ~45–80× larger). `GALLOP_TRITON_FAST_TRIG` defaults
on; §12 of HANDOVER carries the evidence.
*Exit:* met — `fast_trig_check.py` green, timing table and error band recorded,
selexipag matrix ran on the adopted path.

**1.7 PSO flag isolation and clamp sweep — RUNNING (quick round).** See TODO
1.7 and HANDOVER §13. The 9-arm sorbitol isolation (100×1k, 20 it, 5 seeds)
found the **clamp** is the cause of the new-defaults regression: `new_q10`
63/500 (12.6 %) vs `orig` 47/500 (9.4 %) vs `new_q25` 31/500 (6.2 %); large
clamps are catastrophic (q50 17, q75 8, q100 11). The clamp is a fraction of the
**cell edge**, so the optimum need not transfer (0.10 turn is 2.43/2.06/0.49 Å
on sorbitol vs 3.80/0.61/2.25 Å on selexipag). Pairing caveat: `HAAR=0` runs
use an unseeded LHC — only `HAAR=1` arms are paired; `orig` comparisons are
unpaired (Fisher exact). Quick round: selexipag `new_q10` 3 seeds, sorbitol
`new_q05`, sorbitol `new_q10_noasu`, selexipag `new_q15` seed 1234.

**1.8 Permutation (S_k) invariance — IMPLEMENTED, VALIDATED, WIRED behind
`GALLOP_PSO_PERM` (default off).** `gallop/optim/permutation.py` implements
exact-identity detection (selexipag S₂ accepted; D-sorbitol rejected — Z'=3,
internal geometry differs), layout-aware torsion columns, and per-particle
assignment. Validated by `permutation_check.py` (no-op bit-identical; swap
invariance 1.9e-15 / 2.3e-15 in both layouts); a live selexipag run repaired
27 % of crossed particle-copies. Not adopted — needs a multi-seed selexipag
comparison. See TODO 1.8.

**1.9 Profile χ² algebraic identity — IMPLEMENTED, default on; F8 fixed; docs
done; A.11 tests landed in `tests/core/test_chisqd.py`.** `chisqd._ProfChisqdIdentity` + `M, b, c, D`
constants from `tensor_prep.get_profile_tensors`. Validated: forward 1.3–2.3e-6,
weighted gradients 4.5–6.6e-7 (max denom), top-50 ranking identical on all four
datasets; ~4.6× at N=1000 on selexipag, ~3.6× end-to-end on a 20-iteration
verapamil run with the same 5/10 solved and same global best. HANDOVER §14 and
A.11 written. **F8 fixed:** `get_profile_tensors` skips building `M,b,c,D` when
`GALLOP_PROFILE_IDENTITY=0` (revert cost-neutral), cache is a bounded LRU (max 4),
includes the identity flag in the key and pins the source numpy arrays so id
reuse cannot produce stale hits. **Decision:** identity is canonical (plan
§2.5.9); the env var is the one-release oracle switch, removed in Phase 5.
Tests: A.11 pytest coverage landed in `tests/core/test_chisqd.py`.

**1.2 / 1.3 outcome (done in worktree `refactor`).** `tests/tools/generate_baselines.py`
captured 12 fixtures (`chain_*`, `intensity_*`, `minimise_*` — Verapamil/Famotidine ×
reference CPU / fused CUDA) with metadata JSON; repo-owned data + synthetic CIFs,
small N (64 / 256), captured alongside the PSO batch. `tests/tools/compare_baselines.py`
recomputes and checks them against the §10 tolerance gates (exact for inputs/indices;
tolerance-based across runs/devices; ranking gate with rank-boundary tie rule):
12/12 PASS.

### Phase 2 — Test scaffold + core equivalence tests (3–4 days)

Minimal mirrored `tests/` tree, `conftest.py`, `cuda` + `triton` markers with
`gpu` kept as an alias and auto-skip, pyproject pytest config, dev extras, one
`test_import_smoke`. Pytest collection policy must be explicit: mirrored test
dirs contain duplicate basenames (`test_restraints.py` in config/core/optim,
`test_cif.py` in io/report) → use `--import-mode=importlib` or `__init__.py` per
dir; `norecursedirs` excludes `tests/tools` (its repro scripts include
`test_triton_zm.py`); `conftest.py` inserts repo root (later `src/`) at
`sys.path[0]` and asserts `gallop.__file__` is inside the repository (the venv
editable install points at the main checkout). **Cache hardening lands here**, not in Phase 7 (T-D1 /
§3.4.2): the fragment key gains `(shape, dtype, device)` per tensor alongside
the `id()`s and the static key gains `dtype`, then DT-4 pins both — otherwise
DT-4c cannot go green. Port in order: NeRF NumPy↔Torch, quaternion invariants,
scattering-factor limits, closed-form χ² (+ ranking), restraint analytics,
LR-schedule closed forms, the `minimise` contract/improvement family (OL-6…16),
INT-3 family per §2.3 (weighted gradients, allowed-mask derivation),
ZM/intensity forward-vs-fused equivalence, cache-correctness (stale-hit attempt
after free, key discipline), dispatcher matrix (every backend/layout/dtype
combination routes as documented; capability predicates).
*Exit:* canonical command `pytest -m "not cuda and not slow"` green on a
CPU-only checkout with Streamlit and Triton absent (`gpu` accepted as an alias);
fused tests skip cleanly without CUDA/Triton.

### Phase 3 — Packaging, imports, tooling guardrails (1 day)

Single-source version (Phase 0.1 fixes the current drift 0.1.13 vs 0.1.3);
declare missing deps (matplotlib, pandas,
monty or lazy-import them); declare the `cuda` extra (`triton==3.3.*`;
`triton-windows==3.3.*` on win32 — `uv.lock` already carries triton 3.3.1 on
Linux x86_64 through torch 2.7.1, but the dependency must be explicit and
Windows adds the fork), and **verify the pin rationale** against the Triton
release notes for the candidate line before writing the pin comment (§2.5);
state and apply the torch/triton pin policy (the validated combination is torch
2.7.1 + triton 3.3.1; `pyproject.toml` currently floats `torch>=2.6.0`, which is
incompatible with a hard Triton pin). Introduce the `ui` extra **with** an
explicit lazy-import code workstream — `matplotlib` in `optim/local.py`,
`py3Dmol` in `files/__init__.py`, and the eager re-exports in
`gallop/__init__.py` — so `import gallop` works headless. `ruff`, mypy ratchet,
`import-linter` (core→no pydantic/UI/Triton imports; `core/backends` is the only
Triton importer), `pre-commit`, CI (lint → types → contracts → import → CPU
suite). Logging replaces dispatch `print`s (core scope; the UI files follow in
Phase 10); `.gpx` trust boundary documented (F32). **Licensing cleanup
(deferred to submission/release, maintainer decision):** at submission replace
the GPL-3.0 `LICENSE` with MIT, update `pyproject.toml` license metadata, and
remove the existing per-file `# Copyright (c) Mark Spillman.` / GPL notice
headers from all source files; add no copyright headers to source. Use `Copyright (c) 2026 Mark Spillman` as the single
copyright notice line in the MIT `LICENSE`.
*Exit:* CI green; a core-only install (no `ui`, no `cuda`) imports and runs the
Python API on CPU; at submission `LICENSE` and package metadata report MIT and
no active source file carries a GPL or `Copyright (c) Mark Spillman` notice.

### Phase 4 — Mechanical rename to the §6.2 layout (1 day)

Moves + renames only (`Structure`→`Crystal`, `Z_matrix`→`Fragment`,
`files/`→`io/`+`report/`, new `api/`, `config/`, `core/` homes **including the
Triton files**; the `core/backends/selector.py` selector itself is created in
Phase 5 and re-exported from `core/backends/__init__.py`), **the repo-root
`src/` layout move** (`gallop/` →
`src/gallop/`, `pyproject` `packages.find where=["src"]`, pytest
`testpaths=["tests"]`, import-linter and tool path-root updates; the Phase 2
`tests/` tree already mirrors the target module directories), **plus the
`chi2`→`chisqd` naming pass** (`gallop/core/chisqd.py`,
`get_chisqd`, `get_chisqd_from_cif`, `chi_2`/`chi2` locals → `chisqd`,
`ChisqdInputs`/`normalise_chisqd_inputs`;
`calc_int_chisqd`/`calc_prof_chisqd` already correct — target §2 note; legacy
identity env/fields deleted in Phase 5), extraction of `files/__init__.py`
implementations into `report/` modules and `optim/__init__.py::seed_everything`
into `optim/seeding.py` (leaving package initialisers as public
re-exports/interfaces only), dead-code deletion (the whole duplicated
`zm_to_cart_writer`/`unrolled_module_writer` machinery — both copies are
unreachable, §2.5.7 — and F10's identical branch), README
example repair (F31, which also fixes the stale `chi2.calc_chisqd` name). No
signature or semantic change; backend behaviour identical per Phase 1 fixtures.
*Exit:* fixtures reproduce within tolerance on both backends; `gallop-ui`
launches; README example runs; package initialisers contain no implementation
logic.

### Phase 5 — Pydantic boundary, parser registry, backend config (2–3 days)

`config/` (`RunSettings` incl. backend/block/compile fields, enums,
`Restraint` union, `RunRequest`, `RunSummary`, `UIState` split),
`api/results.py` (`RunResult` + key mapping, recording the resolved backend),
`io/` registry + `CrystalData` dataclass with `__post_init__`,
`UnknownSourceError`, `exit()`→exceptions (F15), validation asserts→models
(F14). `core/backends/selector.py` (re-exported by `core/backends/__init__.py`): the
`Backend` enum, capability predicates encoding today's `Unsupported`
conditions, `auto` resolution, and `BackendUnavailableError(ValueError)` for
explicit-but-incapable requests;
*Errata (Phase 8.1/final audit):* `_COMPILED_SGS` and the 22 branch table were
deleted; the compile tier now compiles the generic traceable expansion for all
SGs and is auto-selected only on CUDA. Env-var reads removed (legacy names
deleted, not aliased — §4.2); the frozen `Settings` carries the kernel block
size; conversion `RunSettings`→`Settings` is one function in `api/`. *Errata:*
the unused reserved `SGNotSupportedError`, `FragmentGeometryError` and
`TopologyChangedError` placeholders were deleted in the final audit
remediation; current exceptions are `GallopError`/`UnknownSourceError` in
`gallop/errors.py` plus `BackendUnavailableError` in `core/backends/selector.py`.
The contract also
freezes the semantic signatures (`calculate_intensities`, `asymmetric_coords`,
`calc_int_chisqd`, `get_chisqd`) as typed keyword calls — no `*args/**kwargs`;
`RunSettings` carries no legacy `chisqd_form` switch (identity is canonical;
Phase 1 fixtures hold the original numbers, §2.5.9).
*Exit:* settings round-trip identity; invalid files/restraints error clearly;
reference/fused/compile paths selectable from config, not environment;
predicate unit tests (DT-1) green without a GPU.

### Phase 5.6 — RunSettings composition and settings/result clean-break removal (DONE, `d9967d6`)

Merge the former 5.6 settings/result compatibility work with 5.7 so the settings
schema is touched once. `RunSettings` becomes a small composition root over
focused, independently validated pydantic models, each owning defaults,
constraints and validators:

- `run: RunControlSettings` — runs/iterations, seed, device, particle division.
- `structure: StructureSettings` — hydrogen handling, temperature, structure
  options.
- `calculation: CalculationSettings` — reflection inclusion/cutoff,
  Debye-Waller, preferred orientation.
- `optimiser: LocalOptimiserSettings` — optimiser, LR/cooldown/search, loss,
  torsion shadowing, restraint weight policy and restraint specs.
- `pso: ParticleSwarmSettings` — swarms/size, communication/randomisation,
  inertia/velocity, representation/ASU/permutation and clamp fields.
- `backend: BackendSettings` — backend/domain overrides, block size, compile
  policy/mode.

**Canonical schema decision.** Settings JSON groups fields under the six section
keys above (no flat-key alias adapter); `UIState` remains a separate model. The
shipped default is a JSON document with top-level `run_settings` (the grouped
sections) and `ui_state` objects, each validated by its own model; the combined
flat loader is deleted, and Streamlit loads/saves the two typed objects
directly. Environment variables keep the documented flat `GALLOP_<FIELD>`
names (unique field names across sections, e.g. `GALLOP_BACKEND`,
`GALLOP_TRITON_BLOCK_S`) as the canonical env contract; legacy env names remain
deleted (no aliases). No compatibility/flat JSON adapter is retained.

**Clean-break deletions.** Delete `split_settings_mapping`,
`load_settings_file`, `LEGACY_KEY_MAP`, `RunResult.from_legacy_dict`,
`RunResult.to_legacy_dict`, `optim.local.get_minimiser_settings` and the
mutable settings-dict plumbing across `local.minimise`, `Swarm.update_position`,
`api/multigpu.py`, Streamlit, tests and tools. `local.minimise` and
`multigpu.minimise` return/consume typed `RunResult` fields directly; frozen
`Settings` plus explicit typed parameters replace dict plumbing. Update
`Default.json`, Streamlit load/save, tests/tools and README to the grouped typed
schema. Preserve defaults, validation semantics and numerical/backend
behaviour; make `run_settings_to_settings` the single conversion.

*Exit:* `RunSettings` has no flat scientific field list of its own; each
submodel validates independently and in composition; grouped defaults/round-trip
and conversion-equivalence tests pass (defaults plus a representative complete
config including restraints/backend/PSO); invalid nested/cross-section fields
error clearly; active tree grep-clean for `LEGACY_KEY_MAP`, `from_legacy_dict`,
`to_legacy_dict`, `split_settings_mapping`, `load_settings_file`,
`get_minimiser_settings`; Streamlit loads/saves typed settings; CPU/Triton/slow
suites and 12/12 baselines green.

### Phase 5.7 — Canonical `chi2` → `chisqd` spelling sweep (DONE, `8b70dcb`)

Sweep every active `chi2`/`chi_2` variant to `chisqd` across source, tests,
tools, README/help and serialised metadata. Scope includes the whole active tree
(not only a subset): `optim/swarm.py`, `core/chisqd_inputs.py`, `optim/settings.py`,
`config/settings.py`, report writers, settings values (`chi2`/`min_chi2` →
`chisqd`/`min_chisqd` and `RestraintWeightType` members), result/tool JSON keys,
baseline metadata/array keys (`chi2_*`), UI/log strings, comments, docstrings
and test names/data. Handle `.npz`/JSON fixture key renames deterministically
with values unchanged (or a reviewed re-base if a key rename is not separable;
never widen golden tolerances). Keep only genuinely external format metadata
field names and historical plan prose; the historical archive was later removed.

*Exit:* active source/tests/tools/README/metadata grep clean for `chi_?2`
(case-insensitive, excluding historical plans and archived repro); all 12
baseline fixtures pass with unchanged numerics; CPU/Triton/slow suites,
format/lint/type/import gates green.

### Phase 5.8 — Expanded IO boundary: pydantic PXRD data, readers/writers, gemmi CIFs and logging (DONE, `9c35160`)

**Boundary definition.** `gallop.io` owns all external-format reading and
writing: PXRD input parsers and the validated PXRD data model, Z-matrix readers
(DASH and Gaussian formats), CIF reading/writing, and result outputs
(CIF/trajectory/JSON or other serialised results). Serialization code currently
elsewhere (`core.fragments`/`Crystal` Z-matrix and CIF parsing glue, CIF
read/write and result writers in `report/`) moves/refactors into `gallop.io`
(owning also `optim/local.py`, `optim/swarm.py`, `api/multigpu.py`, `app` call
sites as needed); `report/` keeps only rendering/visualisation. Define the
typed conversion between IO records and core objects explicitly (IO parses into
pydantic records; a boundary function converts to core `Crystal`/`Fragment` and
returns typed result payloads); core/optim remain pydantic-free. Update
import-linter contracts: pydantic allowed in `config` and `io`,
`pydantic_settings` only in `config`; core/optim cannot import pydantic or
config, and any narrow `core.crystal -> io` edge is reduced/documented.
Set the `io/results.py` writer API here before Phase 6.5 consumes it.

**Pydantic at the IO boundary.** Rename `CrystalData` → **`PxrdData`** and
replace the manual dataclass `__post_init__` validation farm with a pydantic v2
model (`extra="forbid"`, arbitrary-type handling for numpy/pymatgen values,
explicit validators/serializers where needed) and concise
`field_validator`/`model_validator` checks for shapes/dtypes, finite/positive
values, covariance symmetry/positive diagonal, SG consistency, profile-basis
exclusivity, optional profile fields and unit-cell domains. Use pydantic models
for other external IO records where validation is needed; keep internal runtime
objects (`Settings`, `RunResult` tensors/state, kernels) pydantic-free and
convert once at the IO boundary. Update callers, tests, tools, README and plans
in the same clean-break change.

**Reader/writer rewrite.** Rewrite the four PXRD readers (`io/dash.py`,
`io/gsas.py`, `io/topas.py`, `io/shelx.py`) as focused parser classes
implementing the registry protocol, returning validated `PxrdData` directly
with small typed helpers and clear file/line validation errors (missing
referenced files/metadata, malformed rows/widths, bad numeric tokens, invalid
lengths/SGs/covariances, unsupported cutoffs/extensions); preserve GSAS pickle
warnings and delete raw-dictionary adaptor layers. Refactor Z-matrix, CIF and
result readers/writers into clean typed IO modules with pydantic validation
where data crosses the boundary; delete mutable field bags and compatibility
adapters; keep all existing format behaviours and round-trips tested.

**CIF via gemmi (Windows-verified).** Add `gemmi>=0.7.5` core dependency
(refresh `uv.lock`; non-GPU deps float under lock/CI). Verified PyPI 0.7.5:
`requires_python >=3.9`, win_amd64 wheels cp39–cp314 including cp314t, sdist
available, MPL-2.0/LGPLv3; no win32 wheels (64-bit Windows covered for our
Python >=3.11); add Windows install/CI smoke. Rewrite CIF reading and writing in
`io/cif.py` using gemmi blocks/loops: reading extracts cell/SG/atom
sites/occupancies/DW/ESDs into the pydantic IO model (replacing manual parsing
in `core/chisqd.py`/`report/cif.py`; pymatgen only builds core
`Lattice`/`SpaceGroup` if needed); writing makes `DASHCifWriter` and
result/trajectory CIF output a small gemmi `Document`/`Block` writer preserving
data names, ESDs, symmetry, atoms, occupancies, DW, PO/start-time fields and
filename contracts. Validate read/write via gemmi round-trips, synthetic CIF
fixtures and malformed-CIF errors; compare CIF content rather than whitespace.
Keep gemmi behind the IO boundary.

**Logging completion:** convert remaining Streamlit `print` calls
(`sidebar.py`, `files.py`) to module loggers/reporter feedback; remove the
`src/gallop/app/streamlit/*.py` `T20` exemption and extend the AST print gate
to all `src/gallop` modules. Promoted CLI tools may print command output; no
library code may.

*Exit:* active source/tests/docs use `PxrdData` (no `CrystalData` spelling);
`PxrdData`/IO models use pydantic; IO owns PXRD/Z-matrix/CIF/result
reading/writing including gemmi round-trips and malformed-input tests; parsers
return typed data directly; `io/results.py` API lands for 6.5; import-linter
allows pydantic in IO/config only; no `print()` under `src/gallop` and no
package `T20` ignore; CPU/Triton/slow suites and 12/12 baselines green.

### Phase 6 — Orchestration seam (DONE, `c76e4eb`; Phase 6 audit remediated in `bc6ec75`)

`api/runner.py` owns the loop (shadowing-toggle, randomise-worst as options)
and the **per-run cache ownership** (T-D1 / §3.4.3): it creates and drops the
run's static/fragment caches, leaving the module-level bounded LRUs as a
cross-run convenience only. `multigpu` becomes a backend with merging inside
`RunResult`; the monolithic `minimise` function in `optim/local.py` is
refactored into focused orchestration units (schedules extracted, forward vs
post-processing split, intensity→χ² pairs de-duplicated, explicit typed inputs
and outputs, dead branches/loose keyword plumbing removed, logging instead of
prints, state changes explicit rather than hidden in mutable locals);
callbacks picklable (C5) with a spawn round-trip test for the new backend
objects; device-sync follow-ups from HANDOVER §10.1 done here only if
measurable. The ~1,500-line `Swarm` class in `optim/swarm.py` is also broken
up and simplified (workstream 6.5): keep `Swarm` as a small coordinator owning
state/RNG and the public PSO methods, and extract focused collaborators for
DoF representation/conversion/wrapping/canonicalisation, initial sampling
(LHC/angles/sincos/Haar/torsion KDE/MDB), velocity/position/best/reset updates,
and ASU/minimal-image/fragment-placement layout (using `optim/permutation.py`
for S_k assignment). Remove the scattered representation mode helpers and
move `get_CIF_of_best` out of the optimiser into the IO result writer. Preserve
PSO dynamics and defaults exactly; refactor with explicit typed state and
seeded RNG ownership, no ambient mutation, no compatibility aliases, and full
initial-state/trajectory/result regression coverage.
*Exit:* CPU vs multi-GPU agree within tolerance (never bitwise); UI behaviour
unchanged; short-run compile cost characterised in docs, not asserted in tests;
`Swarm` orchestration is small and delegated, extracted modules have focused
tests, and PSO behaviour/defaults are unchanged under all representation modes.

**Parallel dispatch note (reviewed after 6.2):** `7.1` is the serial
contract step; after it, `7.2` (geometry) and `7.3` (Crystal) are file-disjoint
and can run in parallel, with the non-geometry parts of `7.4` alongside `7.2`
and the geometry signature cleanup after `7.2`. The IO half of `8.2` (setting
tokens/CIF metadata/spglib resolution in `io/`) can start alongside Phase 7
with `Crystal`/ASU integration deferred until `7.3`; `8.1` remains gated on
SG 5/88/148 verdicts, with T-D5 measurement and synthetic fixtures as
independent prework. After `7.4`, `9.1` and `9.2` profiling/static work are
file-disjoint; `9.3` ratchets module-by-module before the final strict flip.
`10.1`/`10.2` can run in parallel once Phase 6 contracts settle, and audits
should use immutable commit snapshots while the next phase starts.

### Phase 7 — Internal model, device policy, tensor bundle (DONE, `021b790`)

`ChisqdInputs` + contiguous/dtype contract + `resolve_device()` (delete the 8
ad-hoc constructions); geometry has one eager implementation (the codegen
machinery was deleted in Phase 4); `PYTHONHASHSEED` fix; `minimise` stops
mutating the crystal (F6);
fragment/static cache **ownership** confirmed against the Runner (key
hardening already landed in Phase 2); `Crystal` decomposition begins only behind
the Phase 1–2 safety net; `jaxtyping` overhead measured — *conditional* on that
number, not assumed (T-D4). **TorchScript retirement lands here:** remove the
remaining `@torch.jit.script` decorators and `# type:` comments (geometry,
intensities, χ², restraints) and delete `_jit_calculate_intensities`, then
apply the frozen typed signatures once `ChisqdInputs` exists. Acceptance
record: eager-vs-scripted CPU measurements (fresh process, fixed seed, N≈10³)
on a packaged example, committed with the Phase 1 metadata.
*Exit:* fixtures incl. CIF path; pickled round-trip for multiprocessing green;
no `torch.jit` under `gallop/`; no `*args/**kwargs` on core/optim public
signatures; CPU eager-vs-scripted measurement recorded.

### Phase 8 — Retire the 22 ITA branches (DONE: 8.2 `dc53a24`/`998147d`/`f4280ba`; 8.1 `64990bd`/`575b7ad`/`7bbcdf1`/`40d6529`)

**Maintainer decision (2026-12-16):** the full symmetry-expansion route using
setting-aware affine matrices is authoritative for **all 22** hard-coded ITA
branches, including SG 5, 88 and 148. Delete all 22 branches; preserve no named
branch variants. Non-standard space-group settings (8.2) must load the correct
setting through the affine matrices first, so **8.2 precedes the 8.1 deletion**.
SG 5 systematic absences are handled by the fallback expansion; SG 88/148
discrepancies are setting-resolution cases handled by 8.2. Phase 1 fixtures
remain the oracle (no one-release window); the SG 5 forbidden-reflection xfail
flips green and is removed with the deletion; `reconcile_sg.py` remains the
gate until the branch deletion lands.
**T-D5 disposition (DONE):** all 22 branches and `_COMPILED_SGS` are deleted; the
traceable generic symmetry-expansion body is compiled for every SG, the compile
tier is retained, and automatic compile selection is restricted to CUDA
(explicit `backend="compile"` remains CPU-capable). Cold-cache CPU and
non-Triton CUDA measurements on the clean measured commit `7bbcdf1` are tracked in
`tests/baselines/compile_vs_reference.json` via
`tests/tools/measure_compile_vs_reference.py`: CPU warm compile/reference ~0.084
(~12×) but first call ~6.77 s and break-even ~266 calls plus a C++/Inductor
toolchain dependency; CUDA warm ratio ~0.343, first call ~3.53 s. Compile
coverage includes SG 14, SG 5 acentric and SG 48 choice 1 with `requires_grad`
and weighted gradients, construction/warm failure fallback and Runner metadata
refresh. The SG 5 forbidden-reflection xfail is removed, and
`reconcile_sg.py`/`sg_oracle_probe.py` are retired with the deletion record in
`tests/tools/README.md`.
*Exit:* all 22 branches (and dead tiers) deleted with the deletion record;
T-D5 disposition recorded; CPU/Triton/slow/baselines green.

### Phase 8.2 — Non-standard space-group settings (DONE, `dc53a24`/`998147d`/`f4280ba`; prerequisite to Phase 8.1 branch deletion)

**Goal.** Support non-standard space-group settings end to end, starting with
DASH `.sdi` inputs that encode an IT number plus setting (for example
`SpaceGroup 64 14:b1 ...` or a token such as `14:3`), without silently
canonicalising them to the default ITA setting. Keep CIF reading/writing
setting-aware too: preserve the H-M name, Hall symbol where present, setting
information and explicit symmetry operations from the CIF block instead of
reducing them to an integer space-group number.

**Reading and representation.** Extend the DASH `.sdi` parser to capture the
DASH space-group token losslessly (IT number, setting token and raw DASH
settings; do not assume the first number is the IT number) and extend the
pydantic IO records (`PxrdData`/`CifData`) to carry the setting information and
symmetry operations explicitly. Replace the lossy
`SpaceGroup.from_int_number(sg_number)` conversion at the core boundary with a
setting-aware resolution step: resolve `(IT number, setting)`/Hall symbol to
the symmetry operations for that setting using pymatgen/spglib's setting
metadata. Add an explicit `spglib` dependency only if pymatgen's interface is
insufficient; verify its Python/Windows wheel coverage and keep it at the
IO/core boundary. Reject unknown or inconsistent settings with a clear
`ValueError` rather than falling back to the standard setting.

**Symmetry and affine matrices.** Build the space-group operations and
affine matrices in the supplied cell basis for the resolved setting (including
axis permutations and origin shifts), and validate closure and cell
compatibility. Use the setting-specific operations consistently for
`Crystal.get_affine_matrices`, centrosymmetry, full-cell expansion,
asymmetric-unit/minimal-image calculations, and CIF output (the CIF writer must
emit the setting-appropriate H-M symbol/operations and must not standardise the
cell). Preserve existing standard-setting SG 2/14 behaviour and golden data.

**Intensity calculations.** The fused Triton intensity path is already
space-group-agnostic: it expands the full-cell prefix with the supplied affine
matrices and does not branch on space-group number. Verify that non-standard
settings work directly through that path (fused versus reference/explicit
symmetry expansion), and do not add per-space-group kernels or restore the old
22 ITA branches for settings. **Non-standard settings must never enter a
standard-setting ITA branch:** regardless of the Phase 8.1 disposition, any
resolved setting other than the default ITA setting for `sg_number` routes to
the generic symmetry-expansion reference/fused implementation, with a test that
a non-standard setting does not select the branch table. This complements Phase
8.1: once the fallback is the only general implementation, setting correctness
comes from the affine matrices rather than legacy SG-specific code.

**Tests and validation.** Add repo-owned synthetic tests for DASH `.sdi`
parsing of `14:b1`/`14:3`-style encodings, CIF setting/Hall/symmetry-op
preservation and round-trip, symmetry operations and affine matrices checked
against spglib/pymatgen for non-standard settings, ASU/minimal-image and CIF
writer behaviour, malformed/unknown-setting errors, and fused-versus-reference
intensity/chisqd equivalence on a non-standard-setting synthetic structure.
Keep CPU/Triton/slow suites and the 12 existing baselines green; no new
unadjudicated ITA branch is introduced.

### Phase 9 — Remaining performance, restraint integration + typing lock (DONE: 9.1/9.2/9.3 complete)

Scattering-table cache + prefix vectorisation (F25) with summation-order
validation; **restraint pipeline refactor and Triton-integration investigation
(after 6.3/7.1/7.3/7.4):** replace the per-iteration mutable restraint tensor
dictionary and TorchScript penalty function with typed frozen restraint input
state built once per run, profile where restraint forward/backward cost sits on
CPU and CUDA (fixed penalty maths versus topology setup, layout conversion,
Python/dict glue and device syncs), and evaluate a fused Triton penalty/backward
kernel against a clean reference implementation. The investigation is
measurement-gated: a Triton restraint backend is implemented only if profiling
shows a material end-to-end saving across realistic restraint counts; otherwise
keep a single clean eager reference path with the static setup/layout fixes.
Fused restraints must use the canonical layout contract, consume the same
typed restraint specification/index mapping (including hydrogen-filtered
indices and all three restraint types), preserve weighted-gradient semantics
and objective weighting (`chisqd`/`min_chisqd`/`constant`), and have reference
oracle equivalence gates (forward, weighted gradients, mixed distances/angles/
torsions, empty-restraint fast path, CPU/CUDA). ZM slicing/`cat` glue
(CUDA-graph only with extreme caution per §11.7) only if Phase 6 profiling
still justifies it; mypy strict flipped to blocking on
`core`/`io`/`config`/`api`/`optim`; `CHANGELOG.md` + README migration table.
*Exit:* profile **and** χ²-equivalence; restraint profiling report with a
written go/no-go and typed static setup tests (and Triton equivalence gates if
adopted); strict CI green.

### Phase 10 — App extraction, additive UI pins (1–2 days, droppable; DONE)

Streamlit code to `app/streamlit/` (extracting `streamlit_utils/__init__.py`
implementations into named modules; initialisers re-export interfaces only),
`pkill` reset → session state (F17),
`SFL-1` tuple-order pin + SET-4/SST-4 schema pins (+ the rest of Phase 6 of the
testing plan only if cheap). Quarantine APP-3 (full example run) as `slow+ui`,
never a core gate. **Naming note (resolved):** the former `cli.py` was only the Streamlit launcher; it was moved to `gallop/app/streamlit/launcher.py` in workstream 10.3 with the `gallop-ui` entry point updated and no real CLI added.
*Exit:* CPU-only install runs the API; full install runs the app; dropping this
phase invalidates nothing above.

**Estimate.** The phase estimates above sum to **19–27.5 working days solo**
(18–25.5 with Phase 10 dropped), not the 12–19 first written: that figure did
not add up against its own per-phase numbers (vs 9.5–13 in the testing plan,
which under-counts fixture synthesis, baseline review, and the Triton
maintenance surface). The 1.6 probe added 0.5–1 day to Phase 1, and its finding opened 1.7 (flag isolation + clamp sweep) and 1.8 (permutation, ~410 lines) — in practice ≥3–4 GPU-days and a further ~1 day of documentation/tests (1.9), none of it in the original estimate. Phases 0–3 are
the shippable core safety net; stop-or-continue decisions happen there, not
mid-rename.

### Completed work item — throughput and Triton auto-tuning

- **Particle-count throughput auto-tuning + Triton kernel auto-tuning — DONE.** Plan, implementation summary and tools are recorded in `plans/throughput_autotuning_plan.md`. Added opt-in auto population (`pso.particle_count_mode="auto_throughput"`) with real local-step probe, cache, plateau selection, memory/time/OOM fallback and fixed per-swarm-size swarm-count selection (single-CUDA v1; no chunking/multi-GPU); Triton block auto-tuning (`backend.triton_block_mode="auto"`, `backend.intensity_triton_blocks="auto"`, now the defaults) with persistent hardware/runtime/shape-keyed cache, tested-default fallback and resolved block flow through local loop/intensity dispatch; Runner/preflight/UI integration with tuning phase, Estimate/Recompute panel and snapshot/manifest provenance; standalone probe/benchmark tools and CPU/GPU validation. `torch.compile(mode="max-autotune")` remains deferred as a separate spike.

### Scheduled next work — Debye-Waller factor annealing (Phase 1 only)

- **Phase 1: fixed global additive DW annealing over outer GALLOP iterations.** Detailed scope, settings contract, schedule semantics, prefix integration, provenance and validation plan are in `plans/dw_factor_annealing_plan.md`. Add an off-by-default `calculation.dw_annealing_*` global additive boost schedule (`linear`/`cosine`), apply `exp(-ΔB(t) s²)` to the existing scattering prefix once per outer iteration per independent run (learning-rate search uses the iteration-zero boost), propagate through Runner/local minimiser/MultiGpuBackend, record schedule/effective boosts in metadata/logs, and keep existing runs bit-for-bit unchanged when disabled. **Out of scope:** learned DW parameters, H/non-H split, per-atom DW factors, within-LO step annealing and CIF B-factor output changes. Validate schedule/prefix/backend consistency, settings/env/JSON/metadata, LR/multi-GPU plumbing, caches and baselines; run a fixed-seed packaged-example experiment and leave the feature off by default pending evidence.

### Backlog — explicitly not scheduled (do not start before 1.6 reports)

- **Profile χ² objective ablation — `log(sum(chisqd))` loss.** Observation: minima found when optimising profile χ² appear approximately lognormal rather than normally distributed. Test `log(sum(chisqd))` as a candidate local-minimiser loss/objective and ablate it against `sum`, `sse` and `xlogx` on profile-χ² runs when selecting the profile-χ² objective form. Evaluate convergence quality, solve rate, distribution of minima/tail behaviour and numerical stability near zero χ² (clamped/`xlogy` handling); default remains unchanged pending evidence.
- **Gradient-based local optimiser, learning-rate schedule and learning-rate finder ablation (paused).** Detailed benchmark specification, dataset split (6 dev / 3 holdout local-only datasets), schedule/loss/hyperparameter grids, summary-only metric rules, completed LR-calibration status, and remaining run counts/timing estimates are recorded in `plans/local_optimiser_benchmark_plan.md`. Current decisions: focus on convergence speed/rate with intensity and profile χ² tracks, no ground-truth χ² targets; decaying schedules floor at 10% of peak LR; L-BFGS dropped for the moment; sequential single-worker execution only; current library defaults unchanged pending evidence.

- **B1 CUDA graphs for the ZM glue.** ~1 ms of PyTorch slicing/`cat` around the
  chain; sm_75 + CUDA 12.6 + torch 2.7.1 support capture. Needs static input
  buffers, copy-in/replay/copy-out and a captured backward. Trigger: 1.6
  adopted. Expected ~0.2–0.6 ms.
- **B2 Reflection reduction.** Early-iteration low-resolution or weak-reflection
  subsets, full set for refinement. Speed ~linear in `n_refl`; the cost is a
  quality/PSO gate (behavioural), not a tolerance check. Trigger: 1.6 adopted
  and the 1.5 convergence protocol exists.
- **B3 Phase factorisation.** Per-axis exponential tables to replace trig with
  complex multiplies. Tables are a few hundred MB at N=10⁴ and multiple GB at
  N=10⁵ (does not fit 6 GB). Prototype at N≤10k only, and only if 1.6 leaves
  the kernel demonstrably SFU-bound.
- **B5 `cli.py` is a UI launcher, not a CLI (resolved).** The Streamlit launcher
  was moved to `src/gallop/app/streamlit/launcher.py` with the `gallop-ui`
  console entry point updated in workstream 10.3; no real CLI was added.
- **B4 bf16/TF32 — rejected.** No tensor-core work in the hot path (elementwise
  SFU, not matmul); the only matmul is small and cancellation-limited; bf16
  needs sm_80+ and cannot be tested on the validated card. Do not retry
  without a tensor-core reformulation.

## 6. Risks

1. Rename-can't-be-mechanical (import side effects, `__module__`-dependent
   paths) — mitigated by Phase 0–1 fixtures and Phase 4 isolation.
2. Triton pinning/arch drift (version, sm_75 autotune, CPU absence) — mitigated
   by optional dependency, reference fallback, and `triton`-split markers.
3. `extra="forbid"` breaking saved settings files — mitigated by the
   `RunSettings`/`UIState` split, with old files updated at release.
4. Packaged examples insufficient (F33) — **not resolved; external data is
   not part of the repository**: still only SG 2 (Verapamil) and SG 14
   (Famotidine) are packaged. Real datasets for SG 18/19/14 exist only on the
   maintainer's machine (D-sorbitol, Ritonavir, Selexipag, CT-DMF2) and are
   intentionally not committed or packaged. Phase 8 still requires synthetic
   per-SG fixtures for the remaining branches, and 18 have no reference data
   (the external datasets may be used for local-only checks but must not seed
   committed fixtures/baselines).
5. Baseline-as-bug (goldens enshrine D1/D2/D11 etc.) — mitigated by
   `regression_baseline` marking + D-number comments on every characterisation.

## Pre-push hardening (complete)

All mandatory hardening workstreams recorded in `plans/TODO.md` §"Pre-push hardening" are complete: A1–A4 defects fixed and unpinned, B1–B12 architecture/docs/tooling items done (including B10 terminology, B11 optim packages, B12 data/asset splits), full final gates rerun, and `development` pushed to `origin`.

## Final delivery

Completed: intermediate work stayed on `refactor` with no PRs; the initial final state was pushed to `origin/development` at `caa8042` (`origin/main` remains `afaf30f`), and subsequent browser-UI, auto-tuning and ring-tool work brought `development`/`refactor` to `d0707f6` (local and remote verified).

## Final audit

Initial final audit completed read-only on immutable snapshot `fe42bdb` with verdict APPROVE WITH NOTES (no P0/product P1); remediation landed in `e6c66fe`/`9ea8f5c`. Pre-push hardening A1–A4/B1–B12 and final B9 gates completed. After delivery, eight further adversarial audit/remediation rounds were run and resolved through `caa8042`, including correctness/cache/profile/swarm/backend-dispatch fixes and full gate reruns (latest: CPU 886 passed / 46 deselected, UI 121, slow UI 1, Triton 41, slow 5, baselines 12/12, smoke passed, Ruff/format clean, mypy 104 files, import-linter 10/10).

## 7. Definition of done

1. Phases 0–3 green: CPU-only `pytest -m "not cuda and not slow"` from clean
   checkout with Streamlit absent; GPU/Triton tests skip cleanly.
2. Every P0 core ID has a test; every core defect row is covered by a test pin /
   characterisation describing the domain behaviour (plan/defect IDs stay in
   planning docs, not in active code/tests per the standing language rule).
   *Errata:* the four historical strict-xfail pins were fixed and unpinned in
   pre-push hardening A1–A3, so the canonical suite has zero xfails; SG 5/88/148
   verdicts are recorded as fallback-authoritative and all 22 branches were
   deleted. Target-document decisions are cited as `T-Dn` (§0 status note):
   `T-D4` measured in Phase 7, `T-D5` resolved in Phase 8, `T-D38` open
   (provisional PSO defaults), `T-D39` resolved in packaging pins.
3. Dual-path baselines committed with metadata + regeneration command; no test
   asserts bitwise equality across numerically distinct paths or devices;
   bitwise *is* required where the operation is a pure layout permutation
   (atom-major ↔ sample-major, DT-3); gradient tests all use non-uniform
   `grad_out`.
4. `import gallop` headless; `ui` extra gates only the app; import contracts
   enforced in CI; version single-sourced; `.gpx` boundary documented; no
   `torch.jit` under `gallop/`; no `*args/**kwargs` on core/optim public
   signatures; the CPU eager-vs-scripted measurement recorded.
5. Hard break shipped as v0.2.0 with migration table; old paths deleted, no
   shims, no `gallop.legacy`, and no compatibility bridges (legacy key maps,
   dictionary loaders/adapters or raw-dict parser wrappers).
6. (Optional) Phase 10: app runs from its new home; UI pins additive only.

## 8. Open questions (for the maintainer) — status updated

1. SG 88/148 authority: **resolved** — fallback/setting-aware expansion is authoritative for all 22 branches; branches deleted in Phase 8.1.
2. D11 single-crystal profile skip: **resolved** — kept as intentional and characterised/pinned in tests.
3. Angle-restraint UI format (D26): **resolved** — six-field format only; degenerate five-field variant deleted.
4. Settings save location (D27): **resolved** — user-writable platform data directory with packaged `Default.json` fallback.
5. Real anonymised `.gpx`/TOPAS/SHELX files available? **open/limited** — no external datasets committed; synthetic/repo-owned fixtures only (F33 data coverage remains explicit).
6. jaxtyping/beartype always-on vs measure-first: **resolved** — measured T-D4 overhead (~26 µs/call) and not enabled at runtime; static typing + explicit boundary validation.
7. Coverage gate: **resolved** — package-level blocking `fail_under = 80` with dedicated combined CPU+UI coverage CI job (B6); GPU/Triton/slow paths excluded and documented.
8. Triton floor version + supported architectures: **resolved/pinned** — `triton==3.3.*` / `triton-windows==3.3.*`, validated RTX 2060 sm_75 baseline.
9. PSO defaults: **provisional/open** — keep wrap/quat/Haar/ASU with q10 clamp and PERM off; revisit after this refactor as separate maintainer work.
10. CUDA lock bump vs win32 cu118 pin (T-D39): **resolved** — `torch==2.7.1` with cu118 explicit Windows index and universal lock carrying both resolutions.
