# GALLOP — Target architecture (v0.2.0, post-HANDOVER revision)

**Status.** This document replaces §6–§8 of `structure_analysis.md` rev 3
(principles, target layout, migration plan). It does **not** replace §1–§5 and
the appendices of that document: the findings (F1–F33), constraints catalogue,
and evidence index remain the normative evidence base and are referenced by ID
below. `plan.md` gives the phased execution order; this document is the
build-to print. `testing_addendum.md` carries the corresponding test deltas.

**Why a revision was needed.** Rev 3 was written for a TorchScript world: the
JIT edge (§6.6), the dispatch-outside-JIT rule (C3), and the 22-branch
refactor (Phase 7) assumed `@torch.jit.script` kernels selected per space
group. The performance work changed the active numerical path:

- a three-tier intensity dispatcher (Triton → `torch.compile` → TorchScript),
- a two-tier ZM→Cart dispatcher (Triton → reference),
- a χ² algebraic-identity dispatcher,
- two new modules (`intensities_triton.py`, `zm_to_cart_triton.py`),
- module-level bounded caches, dual tensor layouts, and six ambient env vars.

The previous target described none of this. This revision grounds the design
in the code as inspected (see §0), keeps what survives from rev 3, and turns
the new debt into specified components instead of prose.

---

## 0. Ground truth: what the performance code actually does

Verified by reading `gallop/{intensities,zm_to_cart,chisqd}.py`,
`gallop/{intensities_triton,zm_to_cart_triton}.py`, and `pyproject.toml`
(read-only; nothing executed). This section exists so the design cannot drift
from reality again.

**0.1 Dispatchers (all `*args/**kwargs` + env reads + `print`).**

| Entry point | Tiers in order | Control |
|---|---|---|
| `zm_to_cart.get_asymmetric_coords` | Triton → reference | `GALLOP_TRITON=0` forces reference; `GALLOP_TRITON_BLOCK` sets block size; Triton import failure prints and falls back; `Unsupported` falls through; `atom_major=True` with reference raises `NotImplementedError` |
| `intensities.calculate_intensities` | Triton → `torch.compile` (22 SGs) → TorchScript | `GALLOP_TRITON_INTENSITIES=0`, `GALLOP_COMPILE_INTENSITIES=0`, `GALLOP_COMPILE_MODE`; compile-trace failure disables compile for the process; `coords_sample_major=False` permuted back for non-Triton tiers |
| `chisqd.calc_int_chisqd` | identity → reference | `GALLOP_CHISQD_IDENTITY=0`; pure-torch both tiers, no device gating |
| `chisqd.calc_prof_chisqd` | algebraic identity → reference | `GALLOP_PROFILE_IDENTITY=0`; identity needs `M,b,c,D,n_points` from `get_profile_tensors` (cached on `Structure`; unbounded id-keyed — to harden) |
| `intensities_triton.calculate_fallback_intensities` | fast trig (`fast_cosf`/`fast_sinf` after `_reduce_phase`) ← accurate libdevice | `GALLOP_TRITON_FAST_TRIG=0`; block sizes follow the trig path (`BLOCK_S_FB_ACC=32` vs 128); test override `GALLOP_TRITON_INT_BLOCKS` |
| `chisqd.get_chisqd` | fused-layout pipeline → sample-major pipeline | `try: atom_major=True` / `except NotImplementedError` |

**0.2 The Triton intensity path is space-group-agnostic.** It implements only
the general P1/P-1 fallback over full-cell contents (asymmetric coords +
full-cell prefix + affine matrices, with in-kernel symmetry expansion and
centrosymmetric coset halving). There is **no SG gating** in the Triton path —
it raises `Unsupported` only for: non-CUDA input, non-float32 dtype, missing
full-cell prefix / affine matrices, or prefix/shape mismatch. The dispatcher
comment claiming coverage of "(2 and 14)" is stale relative to both the code
and HANDOVER's all-SG claim; the comment is wrong, not the code. Disposition:
delete the comment, specify the real capability predicate (§3.1).

**0.3 The `torch.compile` tier was SG-gated and TorchScript-limited (RESOLVED).**
Historically `_COMPILED_SGS` admitted only dedicated-branch SGs because Dynamo
could not trace the scripted fallback helpers. Phase 8.1 deleted the 22 branches
and `_COMPILED_SGS`, made the generic symmetry-expansion body traceable, and
moved the retained compile tier onto that body for every SG; automatic compile
selection is CUDA-only while explicit `backend="compile"` remains available on
CPU, with the T-D5 measurement tracked in
`tests/baselines/compile_vs_reference.json`.

**0.4 Two layouts are threaded through kwargs.** `atom_major=True`
(ZM→Cart emits `(n_atoms, 3, n_samples)`) pairs with
`coords_sample_major=False` (intensities consume it), skipping two
permute+contiguous copies per iteration. `get_chisqd` negotiates this with
`try/except NotImplementedError`. Restraints consume sample-major. Disposition:
replace exception-driven negotiation with an explicit capability query (§3.3).

**0.5 Two caches, different key disciplines.**
`_STATIC_CACHE` (intensity statics, max 4) keys on
`(data_ptr × 3, shapes, device, centrosymmetric)` and holds keepalives —
sound, modulo dtype missing from the key. `_FRAGMENT_CACHE` (chain fragments,
max 8) keys on **`id()` of five tensors only** — no shape, dtype, or device.
It is saved today by the keepalive (ids cannot recycle while held), but key
hygiene is strictly weaker and eviction re-opens id-reuse. Disposition:
harden the fragment key in place now (§3.4), revisit ownership in Phase 7.

**0.6 The chain remainder is shrinking (follow-up session).** The quaternion→R→L block is now in-register math inside the chain kernels (HANDOVER §11: rot prep 0.26→0.05 ms/iter) via shared `_quat_to_A` / `_rigid_grad_epilogue`-style helpers, and rigid fragments (`dof == 7`) have dedicated fused kernels with PyTorch fallback (CPU / float64 / grad-requiring / non-sample-invariant inputs). What remains in PyTorch is tensor slicing + `cat` glue (~1 ms, CPU-launch-bound, nearly N-independent); the only proposal on the table is whole-loop CUDA-graph capture, which stays gated behind §5's cudagraph caution per §11.7. **Recorded quirk:** `get_rotation_matrices` returns the *transpose* of the conventional quaternion formula (rows `cat`ed along `dim=2`); both fused forward and backward account for it. Anyone re-deriving the maths must start from the reference's self-consistent transpose, not textbooks — the first fused attempt used the conventional formula and was badly wrong.

**0.7 Packaging gap.** `triton` is imported at the top of both Triton modules
but appears **nowhere** in `pyproject.toml` or `uv.lock`. CPU-only installs
work today only because the dispatchers import lazily inside `try/except`.
Disposition: declare it properly as an optional extra (§8).

**0.8 Unit bug relevant to the tensor contract.** `hkl` arrives as a
transposed non-contiguous numpy view; both Triton paths `.contiguous()` it at
entry (intensity `_static_tensors` materialises `hkl_c`; the chain path relies
on dispatcher normalisation). This bit twice during HANDOVER. Disposition: one
normalisation function at the boundary, plus a permanent regression test.

**0.9 A PSO rework is present but absent from HANDOVER.** `git diff` shows ~744 changed lines in `gallop/optim/swarm.py` plus a new `gallop/optim/permutation.py` (~410 lines): **four** default-on ambient flags `GALLOP_PSO_WRAP` / `GALLOP_PSO_QUAT` / `GALLOP_PSO_HAAR` / `GALLOP_PSO_ASU`, plus `GALLOP_PSO_PERM` (default off). HANDOVER §13 describes the work and its measurements; the q25 bundle regressed vs `orig` on sorbitol and selexipag; the **q10 clamp is provisionally adopted** (10% of each periodic range, quaternion 20% of span) with WRAP/QUAT/HAAR/ASU on and PERM off, to be revisited after the refactor. `ASU` adds space-group minimal-image matching per fragment; `PERM` (off) adds the identical-fragment `S_k` assignment. In brief: swarm state moves from `(sin,cos)` pairs to angles-as-angles (halved width; wrapped minimal-image differences so antipodal pulls don't vanish); best-position quaternions are sign-canonicalised (double-cover short-way pull) with velocity projected to the tangent space; initial rotations are Haar-uniform on S³ (Marsaglia, LHC-stratified) with LHCs seeded from the global RNG (the old unseeded LHC was unreproducible); velocity clamping becomes per-DoF in native units. This is **not** a performance refactor — it deliberately changes optimisation dynamics — so the equivalence rule does not apply to it (§1 amendment, §10 contract). The old-width code paths are intact behind the flags and downstream consumers use the converters / `shape` dynamically, so the width change is contained; the missing HANDOVER-style write-up (measured quality effect, §11.5 correction) is a Phase 1 task (plan.md §5).

---

## 1. Principles (rev 3 retained, with amendments)

1. **Hard break at v0.2.0, no shims, no compatibility layers** — unchanged
   and strengthened. Old paths, signatures, dict-shapes, legacy key maps,
   dictionary loaders/adapters, raw-dict parser wrappers and env-var controls
   are deleted, not wrapped, aliased or bridged. When a canonical typed object
   replaces a dictionary or legacy helper, update all callers, tests and tools
   in the same change; there is no `gallop.legacy` and no dual interface.
- **Behavioural changes are improvement-gated, never equivalence-gated.** The kernel work (§3) preserves numerics and is verified by tolerance-equivalence. The PSO rework (§0.9) deliberately changes optimisation dynamics and *cannot* be equivalence-verified; it ships only on measured improvement-or-parity (iterations-to-threshold, final best-χ² across seeds) with the old behaviour one flag away for one release. This is the single exception to the no-algorithmic-change rule and stays quarantined behind its flags until validated.
2. **Typed, but measured.** Full annotations + mypy strict on
   `core/io/config/api/optim`, lenient on `app`, ratcheted per module —
   unchanged. **`jaxtyping` + `beartype` always-on is now conditional**, not
   asserted: wrappers are annotated from day one, enforcement is enabled by
   default on CPU/reference paths, and the optimiser-loop overhead is measured
   in Phase 7 with a written go/no-go (rev 3 asserted this without evidence;
   the critique stands).
3. **Pydantic at the edges only — configuration and IO** — extended: backend
   selection and kernel tuning join `RunSettings` because they are user-facing
   configuration that is currently ambient. The **IO boundary** is also a
   pydantic edge: `gallop.io` owns reading/writing all external formats (PXRD
   data, Z-matrices, CIFs and result outputs) and validates external records
   with concise pydantic models/validators rather than hand-written dataclass
   validation farms. Never in `core`/`optim`/loop/kernels; internal runtime
   objects remain pydantic-free and are converted once at the IO boundary.
4. **One orchestrator, dumb backends.** `api.Runner` owns the loop, the backend
   choice, cache lifetimes, and progress reporting. Kernels never print, never
   read the environment, never touch the filesystem. (This generalises rev 3's
   F3 fix to the new dispatch surface.)
5. **Backends, not branches.** One semantic function per numerical domain;
   implementations are selected, not branched inline. The 22 ITA equations are
   reference oracles pending the SG verdict gate — never the default, never
   extended.
6. **Explicit data, no ambient mutation.** Configuration in, results out —
   unchanged; now also covers caches (bounded, keyed, owned) and layouts
   (declared at the boundary, not smuggled in kwargs).
8. **Self-documenting names.** Types are named for the domain concept they
   represent, not for their implementation detail: `ChisqdInputs` (not
   `TensorBundle`), `Crystal`, `Fragment`, `RunSettings`, `Backend`. Avoid
   `Bundle`, `Data`, `Info`, `Manager`, `Helper`, `Util`, `Object`, `Handler`
   unless the thing genuinely is one. Functions are named for the action they
   perform (`normalise_chisqd_inputs`, `resolve_device`); predicates read as
   assertions (`*_capable`, `is_*`, `has_*`). Modules are named after their
   content (`chisqd_inputs.py`, not `tensors.py`; no `utils.py`). Domain
   abbreviations (`hkl`, `dof`, `chi2`, `asu`, `pso`) stay - they are the
   vocabulary. Where an existing name fails this test, the Phase 4 rename is
   the moment to fix it rather than document around it — e.g. `chi2` → `chisqd`
   (the functions and `chisqd_tensors` already used the right spelling).
   **Docstrings, typing and self-contained language.** Every function and
   method — including tests, fixtures, helpers, and nested functions — has a
   substantive docstring describing its purpose and contract and full type
   annotations on all parameters and return values (`-> None` where nothing is
   returned; precise domain types where practical, `typing.Any` or
   `collections.abc.Callable` only when genuinely dynamic). New code is
   annotated; existing active code is backfilled. Following the layout refactor,
   all active code (source, tests, and promoted tools) must be Ruff-compliant:
   formatted with `ruff format` and passing `ruff check` and
   `ruff format --check` in CI/pre-commit. **Package initialisers**
   (`__init__.py`) are interfaces only: package docstrings/metadata, imports
   and public re-exports, lazy attribute wiring, and type markers — no
   substantive classes, functions, or implementation logic. Core
   implementations live in named modules and are re-exported from the
   initialiser when needed. Names, docstrings, comments,
   type annotations, and user-facing docs use plain domain language and must
   not require internal plan documents to understand: no plan IDs (`T-Dn`,
   `Dn`, `F**`, `SW-8`, `CH-6`, `INT-3a`, `PS-6`, `DT-x`, `A.11`) or
   phase/workstream numbers in code or tests. Describe the domain behaviour
   directly (e.g. "SG 5 systematic-absence leakage"). Plan documents keep IDs
   only for coordination.
7. **Registries for parsers, not for SG kernels.** Rev 3's registry principle
   is narrowed: input formats get a registry (F19 stands); space groups
   explicitly do **not** (HANDOVER proved the table a liability).

## 2. Layout: before → after

Rev 3's §6.2 table stands with the following amendments (Triton files placed,
backend support located, codegen isolated):

```
CURRENT                              TARGET (v0.2.0; under src/)
─────────────────────────────────    ─────────────────────────────────────────
gallop/__init__.py                   gallop/__init__.py        (lazy, version)
                                     gallop/py.typed
                                     gallop/config/
                                       settings.py   RunSettings (composed from atomic section models), UIState, enums
                                       restraints.py Restraint union
                                       request.py    RunRequest
gallop/structure.py            →     gallop/core/crystal.py    Crystal
gallop/z_matrix.py             →     gallop/core/fragments.py  Fragment
gallop/intensities.py          →     gallop/core/intensities.py   (semantic fn + dispatch)
gallop/zm_to_cart_triton.py    →     gallop/core/backends/zmchain_triton.py
gallop/intensities_triton.py   →     gallop/core/backends/intensities_triton.py
                                     gallop/core/backends/selector.py   (Backend enum, capability predicates)
                                     gallop/core/backends/__init__.py   public re-exports only
gallop/chi2.py                 →     gallop/core/chisqd.py        (identity canonical; chi2→chisqd rename, §2 note)
gallop/tensor_prep.py          →     gallop/core/chisqd_inputs.py     ChisqdInputs + normalise_chisqd_inputs()
gallop/zm_to_cart.py           →     gallop/core/geometry.py     (semantic fn + dispatch)
gallop/optim/restraints.py     →     gallop/core/restraints.py
                                     gallop/core/scattering.py  ← extracted (F5/F25)
                                     gallop/core/device.py      ← extracted (F22)
gallop/files/dash.py           →     gallop/io/dash.py
gallop/files/gsas.py           →     gallop/io/gsas.py
gallop/files/topas.py          →     gallop/io/topas.py
gallop/files/shelx.py          →     gallop/io/shelx.py
                                     gallop/io/models.py        PxrdData
                                     gallop/io/registry.py      parser registry (F19)
gallop/files/__init__.py       →     gallop/io/cif.py          CIF read/write via gemmi + pydantic IO models
                                     gallop/io/results.py      result/trajectory writers (typed models)
                                     gallop/io/zmatrix.py      DASH/Gaussian Z-matrix readers
                                     gallop/report/viz.py      py3Dmol (F1/F30) — rendering only
                                     gallop/report/__init__.py  public re-exports only
gallop/optim/local.py          →     gallop/optim/local.py
gallop/optim/swarm.py          →     gallop/optim/swarm.py             small Swarm coordinator/facade
                                       gallop/optim/swarm_representation.py  DoF layout/conversion/wrap/canonicalise
                                       gallop/optim/swarm_initialisation.py  seeded LHC/Haar/KDE/MDB sampling
                                       gallop/optim/swarm_updates.py     velocity/position/best/reset updates
                                       gallop/optim/swarm_asu.py         ASU minimal-image/fragment placement
gallop/optim/permutation.py    →     gallop/optim/permutation.py   S_k assignment, behind pso_perm setting, default off
                                     gallop/optim/schedules.py  ← extracted (F13)
                                     gallop/optim/settings.py   Settings (frozen dataclass, + backend fields)
                                     gallop/api/runner.py       ← NEW (F3; owns backend + caches)
                                     gallop/api/results.py      ← NEW (F11)
gallop/multiGPU.py             →     gallop/api/multigpu.py
gallop/gallop_streamlit.py     →     gallop/app/streamlit/main.py
gallop/streamlit_utils/*       →     gallop/app/streamlit/*     (F1/F2; __init__.py public re-exports only)
gallop/cli.py                        gallop/app/streamlit/launcher.py  (Streamlit UI launcher; gallop-ui entry point)
triton_kernels/                →     tests/tools/               (promoted harness)
sg_oracle_probe.py             →     tests/tools/sg_oracle_probe.py
```

**Repo-root layout (adopted, maintainer decision — the package uses the
standard src-layout and the tests mirror it).** All TARGET paths in the table
above are relative to `src/` (read `gallop/core/...` as `src/gallop/...`); the
`CURRENT` column remains repo-root relative. The tree is:

```
<repo>/
├── src/
│   └── gallop/
│       ├── __init__.py  py.typed
│       ├── api/       config/   core/   core/backends/
│       ├── io/        optim/    report/ app/
│       └── example_data/  user_settings/  (package data)
└── tests/
    ├── conftest.py  test_import_smoke.py  app/test_launcher.py
    ├── api/      test_runner.py  test_results.py  test_multigpu.py
    ├── config/   test_settings.py  test_restraints.py
    ├── core/     test_crystal.py test_fragments.py test_geometry.py
    │             test_intensities.py test_chisqd.py test_chisqd_inputs.py
    │             test_restraints.py test_scattering.py test_device.py
    │             test_backends.py
    ├── io/       test_dash.py test_cif.py test_gsas.py test_topas.py test_shelx.py
    ├── optim/    test_local.py test_swarm.py test_swarm_*.py test_restraints.py
    │             test_schedules.py test_seeding.py test_permutation.py
    ├── report/   test_cif.py test_viz.py test_trajectory.py
    ├── app/      (UI pins, additive Phase 10)
    ├── data/  fixtures/  baselines/  tools/   (shared, non-mirrored)
```

- Test file names mirror the module names (`gallop/core/chisqd.py` →
  `tests/core/test_chisqd.py`); packages with subpackages mirror those too.
  `tests/tools/`, `tests/data/`, `tests/fixtures/` and `tests/baselines/` are
  shared infrastructure and stay top-level (not mirrored).
- The package move to `src/gallop/` happens in the Phase 4 layout commit;
  the Phase 2 scaffold creates the mirrored `tests/` directories already
  (imports initially point at the pre-Phase-4 flat modules and are retargeted
  by the Phase 4 rename). `pyproject.toml` becomes
  `[tool.setuptools.packages.find] where = ["src"]` and
  `[tool.pytest.ini_options] testpaths = ["tests"]`; import-linter contracts and
  the test/tools root calculations are updated in the same commit. `DATA_DIR`
  resolves from `gallop.__file__` (unchanged by the move).

Notes:

- **Naming: `chi2` → `chisqd`.** The module and every public identifier adopt
  the project's existing `chisqd` spelling; Phase 5.7 extends this to **every**
  active `chi2`/`chi_2` variant (including local variables such as `prof_chi2s`,
  dictionary/JSON keys, enum values, settings values, baseline/tool metadata,
  UI/log strings, comments, docstrings, tests, tools and README/help). Only
  genuinely external format field names and historical plan prose retain their
  source spelling; `tests/tools/repro/` is exempt. The renamed module and key
  public identifiers are: `gallop/core/chisqd.py` (was
  `gallop/chi2.py`), `get_chisqd` (was `get_chi_2`), `get_chisqd_from_cif`
  (was `get_chi2_from_CIF`), locals `chi_2`/`chi2` → `chisqd`, plus
  `ChisqdInputs` / `normalise_chisqd_inputs`. The already-correct
  `calc_int_chisqd` / `calc_prof_chisqd` are unchanged. Legacy
  `GALLOP_CHISQD_IDENTITY` and `chisqd_form`/`profile_chisqd_form` were deleted
  in Phase 5 (identity is canonical; fixtures hold the original oracle values).
  The module/public rename landed in Phase 4; the full active spelling sweep is
  Phase 5.7. No signature/semantic change.

- `core/backends/` is a **package with exactly two private modules plus the
  selector**, not a plugin system: no entry points, no third-party backends,
  no per-SG table. If a third implementation ever appears it is a deliberate
  design change, not a registration.
- The duplicated codegen machinery (`zm_to_cart_writer`, `unrolled_module_writer`,
  both copies) is dead and deleted in the Phase 4 rename (plan §2.5.7). No
  runtime codegen remains in the target `core/geometry.py`.
- `tests/tools/` is test infrastructure, not packaging: never imported by
  `gallop/`, excluded from wheels.

## 3. Backend architecture

### 3.1 Selection: explicit setting, capability predicate, safe fallback

```python
# gallop/core/backends/selector.py
class Backend(StrEnum):
    FUSED = "fused"  # Triton kernels; CUDA + float32 only
    COMPILE = "compile"  # torch.compile of dedicated-branch body (intensities only)
    REFERENCE = "reference"  # plain PyTorch / TorchScript; always available
```

Resolution order for one call: **explicit `Settings.backend`** (default
`auto`) → `auto` means FUSED where capable else REFERENCE on the chain/χ²
paths, and FUSED → COMPILE (22 SGs) → REFERENCE on intensities. Each backend
module exposes a pure predicate, e.g.
`chain_capable(external, internal, ...) -> bool` /
`intensities_capable(...) -> bool`, encoding today's `Unsupported` conditions
(CUDA, float32, prefix/affine presence, internal-width match, fragment size).
Dispatch calls the predicate; the `try/except Unsupported` fallback is retained
as a safety net only, not as the primary mechanism — control flow by exception
across a hot loop is a design smell the current `get_chisqd` exhibits and the
target removes.

Failure semantics:

- **Triton not installed / not CUDA / wrong dtype** → normal, expected:
  log once per process (via `logging`, §9) and use the next tier. Never an
  error, never `print`.
- **Triton installed but the call fails mid-run** (e.g. launch error) →
  log a warning and fall back for the rest of the process. A live 500-iteration
  run must never die because the fast path hiccuped (this keeps the current
  compile-tier behaviour and extends it uniformly).
- **Explicit `backend="fused"` but incapable input** → hard error at
  configuration time (`ValueError` naming the unmet condition), not a silent
  fallback. Explicit means explicit.

### 3.2 Per-domain target

**Geometry (ZM→Cart).** Semantic function
`asymmetric_coords(bundle, ...) -> Tensor` in `core/geometry.py`; the fused chain in `core/backends/zmchain_triton.py` handles flexible fragments (`dof > 7`, ≥4 atoms, no shadowing-widened internals) **and** rigid fragments (`dof == 7`) via dedicated kernels, with PyTorch fallback for CPU / float64 / grad-requiring / non-sample-invariant inputs. Quaternion normalisation, R construction and the R@Linv matmul are in-register kernel math (shared `_quat_to_A` / `_rigid_grad_epilogue`-style helpers); the transpose quirk (§0.6) is documented at the helper, with a test that fails if the formula is ever "corrected" to the conventional one. Single-atom fragments and concatenation stay shared PyTorch used by **both** tiers (after the rename there is no circular import to dodge). The `Unsupported`-on-first-3-atoms and shadowing conditions become
predicate clauses with documented reasons.

**Intensities (DONE Phase 8.1).** Semantic function
`calculate_intensities(...)` in `core/intensities.py`. FUSED (the single
fallback kernel, all SGs) is the default on capable input. All 22 hard-coded
ITA branches and `_COMPILED_SGS` are deleted; the reference/production path is
the generic full-cell symmetry expansion for every SG. The compile tier is
retained on that traceable generic body and is auto-selected only on CUDA
(explicit `backend="compile"` works on CPU); measurements and rationale live in
`tests/baselines/compile_vs_reference.json` and `core/backends/selector.py`.
Non-standard space-group settings (for example DASH `14:b1`/`14:3`) are
handled by resolving setting-specific symmetry operations and affine matrices
at the IO/core boundary (pymatgen/spglib setting metadata); the fused kernel
remains all-SG and uses those affine matrices with full-cell expansion, so no
per-setting or legacy ITA branch is added.

**χ².** The algebraic identity **is** the implementation; there is no runtime
`chisqd_form` switch or legacy identity env var. The original formulation's
numbers are frozen in Phase 1 fixtures as the oracle. No gating, no
dtype/device conditions — it is pure PyTorch either way.

### 3.3 Layouts: one canonical, one declared fast path

Sample-major `(n_samples, n_atoms, 3)` is the canonical layout at every public
boundary (Runner, restraints, reporting, reference kernels). Atom-major
`(n_atoms, 3, n_samples)` is a **declared internal fast path** between the
fused chain and the fused intensities, threaded as an explicit argument on the
internal call (not a popped kwarg), recorded in `ChisqdInputs` (§5), and
converted at exactly two points: chain-emit and restraint-consume. The
`try/except NotImplementedError` negotiation in `get_chisqd` is deleted; the
Runner chooses the pipeline from the backend predicate up front.

**Restraint pipeline (Phase 9.2 investigation).** Restraints move to a typed,
frozen input bundle built once per run (atom indices, expected values/weights,
distance/angle/torsion type blocks, hydrogen-filtered indices), rather than a
mutable per-iteration dictionary and TorchScript penalty function. Profile
first on CPU and CUDA to locate cost in penalty maths, setup, layout
conversion and launch/sync overhead. A fused Triton penalty/backward backend
is optional and measurement-gated: adopt only for a material end-to-end saving,
selected through the same backend predicate with the reference penalty as
oracle; otherwise retain one clean eager reference path. Either way restraints
consume the canonical layout at the declared consume point and preserve
weighted-gradient and objective-weighting semantics.

### 3.4 Caches: bounded, keyed, owned, tested

Rules (all are test-asserted, see the addendum):

1. Every cache has a documented owner, a bound, a key, and an invalidation
   story. Unbounded or unkeyed memoisation is a defect.
2. **Immediate hardening (Phase 2, no redesign):** fragment-cache key gains
   per-tensor `(shape, dtype, device)` alongside the `id()`s; static-cache key
   gains `dtype`. Keepalive discipline stays. Sizes (`_MAX_STATIC=4`,
   `_MAX_CACHED=8`) are kept until measured — they are decisions D6.
3. **Ownership (Phase 6/7):** per-run static caches move into the Runner
   (created per GALLOP run, dropped at its end); the module-level bounded LRUs
   remain only as a cross-run convenience with the same key discipline.
   Rationale: per-run ownership makes multiprocessing semantics trivial (each
   spawned worker builds its own) and removes cross-run staleness by
   construction.
4. The numpy coset analysis (`_coset_halving`, O(n_ops²)) never runs per-call:
   it runs once per cache miss. A regression test asserts the miss count over
   N iterations is 1.

### 3.5 What is deleted, and when

| Artifact | Disposition |
|---|---|
| `TO REVERT` blocks + `_*_reference` names | Phase 4 rename resolves them into `backends/` + reference implementations; no `_reference` names survive the hard break |
| `GALLOP_*` ambient reads (`os.environ` at call time) | Phase 5: deleted; env reaches config only through `pydantic-settings` (mapping in §4) |
| `print(...)` dispatch announcements | Phase 3: `logging.getLogger(__name__)` + a `Runner`-level `reporter` callback for UI progress |
| `atom_major` / `coords_sample_major` stealth kwargs | Phase 6: explicit layout threading (§3.3) |
| `_COMPILED_SGS` duplicate list | DONE (Phase 8.1): deleted with the 22 branches; compile tier now compiles the generic expansion for every SG |
| `RunResult` legacy key map + `from_legacy_dict`/`to_legacy_dict` | Phase 5.6: deleted; callers consume canonical `RunResult` fields directly |
| Raw-dict parser adapters (`_crystal_data_from_raw`, wrapper loaders) | DONE (Phase 5.8): deleted; parser classes return validated pydantic `PxrdData` directly |
| `CrystalData` name and manual `__post_init__` validation farm | DONE (Phase 5.8): renamed `PxrdData` and validated with pydantic at the IO boundary |
| Z-matrix/CIF/result serialization inside `core`/`report` | DONE (Phase 5.8): moved/refactored into `gallop.io` as typed validated readers/writers; `report/` renders only |
| Combined settings loader (`load_settings_file`, `split_settings_mapping`) and mutable settings dict (`get_minimiser_settings`) | Phase 5.6: deleted; grouped `RunSettings`/`UIState`/frozen `Settings` only |
| Legacy variant/key aliases in tools and metadata | Phase 5.6/5.7: deleted; one canonical name per concept |
| Any active `chi2`/`chi_2` spelling variant (including `prof_chi2s`) | Phase 5.7: renamed to canonical `chisqd` spelling across code, keys, values, docs and tools |
| Stale "(2 and 14)" comment | Phase 0: corrected to the §0.2 capability statement |
| 22 ITA branches | Phase 8 gate: oracle-then-delete, or preserved named variants per SG verdicts |

## 4. Configuration: env vars fold into `RunSettings`

| Current env var | `RunSettings` field | Type / default | Notes |
|---|---|---|---|
| `GALLOP_TRITON=0` | `backend: Backend \| Literal["auto"]` | `auto` | Chain + intensities follow one setting; per-domain override `geometry_backend` / `intensities_backend` optional, default `None` (= follow `backend`) |
| `GALLOP_TRITON_BLOCK` | `triton_block_s: int` | `128` | Validated `gt=0`; chain ignores it unless fused is active |
| `GALLOP_TRITON_INTENSITIES=0` | (covered by `backend`) | — | No separate flag; one selector |
| `GALLOP_COMPILE_INTENSITIES=0` | `allow_compile: bool` | `True` | Intensities only |
| `GALLOP_COMPILE_MODE` | `compile_mode: str` | `"default"` | Documented: `max-autotune` breaks on χ² (HANDOVER §5) — validated against an allow-list with a clear error |
| `GALLOP_PSO_WRAP=0` | `pso_representation: Literal["angles","sincos"]` | `"angles"` | Behavioural (§0.9); revert window one release, acceptance per §10 PSO contract |
| `GALLOP_PSO_QUAT=0` | `pso_quat_correct: bool` | `True` | Sign canonicalisation + tangent projection; same window |
| `GALLOP_PSO_HAAR=0` | `pso_haar_init: bool` | `True` | Haar-uniform seeded init; same window |
| `GALLOP_PSO_ASU=0` | `pso_asu: bool` | `True` | Space-group minimal-image matching; same window; provisional default (revisit after refactor) |
| `pso_perm` setting (env `GALLOP_PSO_PERM`) | `pso_perm: bool` | `False` | Identical-fragment S_k assignment; validated, not adopted |
| `GALLOP_TRITON_FAST_TRIG=0` | (kernel detail; no field) | `True` | Fast trig + path-dependent block sizes; §12; revert is cost-neutral |
| `GALLOP_TRITON_INT_BLOCKS` | (test override only; no field) | unset | `S_fwd,R_fwd,S_bwd,A_bwd`; harness sweeps only |
| clamp fraction (`PSO_CLAMP_FRACTION = 0.10` in `swarm.py`) | `pso_clamp_frac: float` | `0.10` | Provisionally adopted q10 default (quaternion span fraction = 2× this); revisit after refactor; keep as field before Phase 5 |

`pydantic-settings` binds the `GALLOP_` prefix to the canonical flat field
names (`GALLOP_BACKEND`, `GALLOP_TRITON_BLOCK_S`, ...); legacy env names are
deleted, not aliased. `extra="forbid"` rejects unknown options.

**Composition (Phase 5.6):** `RunSettings` is not a flat field bag. It composes
focused pydantic settings models — `run: RunControlSettings`,
`structure: StructureSettings`, `calculation: CalculationSettings`,
`optimiser: LocalOptimiserSettings`, `pso: ParticleSwarmSettings` and
`backend: BackendSettings` — each owning its defaults, constraints and
validators, with at most cross-section validation on the root. JSON settings
group under these six section keys; the shipped default document has top-level
`run_settings` and `ui_state` objects validated separately; flat JSON keys are
deleted rather than aliased. Environment variables remain the flat canonical
`GALLOP_<FIELD>` names (unique across sections). `api/` converts once to frozen
`optim.settings.Settings` (including backend fields); `optim`/`core` never see
pydantic or the environment. `RunSettings`/`UIState` remain separate: block
sizes and backend names are scientific-run configuration; widget-shaped state
stays in `UIState`.

## 5. Data contracts: `ChisqdInputs` + normalisation

```python
# gallop/core/chisqd_inputs.py
@dataclass(frozen=True, slots=True)
class ChisqdInputs:
    external: Float[Tensor, "n_samples n_dof_ext"]
    internal: Float[Tensor, "n_samples n_dof_int"]
    hkl: Int[Tensor, "3 n_refl"]  # contiguous, normalised once
    prefix_full: Float[Tensor, "n_refl n_cell"]
    prefix_asym: Float[Tensor, "n_refl n_asym"]
    affine: Float[Tensor, "n_ops 4 4"]
    lattice_inv: Float[Tensor, "3 3"]
    observed: Float[Tensor, "n_refl"]
    inv_cov: Float[Tensor, "n_refl n_refl"]
    layout: Layout = Layout.SAMPLE_MAJOR  # explicit fast-path flag
    # fragment index blocks (position/rotation/torsion) as today (TP-1),
    # plus restraint/profile tensors in their existing shapes. Phase 9.2
    # replaces the mutable restraint dictionary with a typed frozen restraint
    # input bundle built once per run.
```

`normalise_chisqd_inputs(...)` runs once per Runner setup: contiguous `hkl`,
dtype/device coercion to the resolved device (§6), shape assertions with
field-level errors (replacing the TP-3/TP-4 `AssertionError`s and the
try/except twotheta fallback in F19). `jaxtyping` annotations ride the
non-kernel wrappers from day one; runtime enforcement (`beartype`) defaults
on for reference/CPU paths and is **measured before being locked on** for the
fused loop (decision D4). `NewType` unit markers are **dropped** from the plan:
the live bug classes are attribute names (D7), index blocks (TP-1), and
CWD dependence (D12) — scalar-unit NewTypes guard none of them, and ceremony
with no bug coverage is worse than none. Revisit only with a bug they would
have caught.

## 6. Device policy and orchestration

`core/device.py::resolve_device()` is the single construction point (F22);
the eight ad-hoc sites die in Phase 7. `api/Runner`:

```python
class Runner:
    def __init__(self, request: RunRequest, reporter: Reporter | None = ...): ...
    def run(self) -> RunResult: ...  # owns loop, backend, per-run caches
```

- Selects backend via predicate (§3.1) at setup; records it in `RunResult`
  metadata alongside versions, seed, device, tolerances.
- Holds per-run caches (§3.4); workers in `multigpu` (spawn) receive
  picklable configuration only — module-level callbacks, frozen settings,
  tensors — never closures or live cache handles (C5 test: spawn round-trip).
- Progress/errors flow through `Reporter` (a `Protocol`: `progress(...)`,
  `warn(...)`), which the Streamlit app adapts to widgets; kernels and `optim`
  never import Streamlit.
- `minimise` decomposition (schedules → `optim/schedules.py`, forward vs
  post-processing split, four intensity→χ² pairs unified) happens under the
  Runner with dual-path fixtures green throughout.
- `Swarm` decomposition (Phase 6.5): the public `Swarm` class becomes a small
  coordinator over focused modules for representation/conversion, initial
  sampling, velocity/position/best updates and ASU/fragment placement
  (`optim/permutation.py` remains the S_k assignment helper). The optimiser
  owns no CIF/result writing (`get_CIF_of_best` moves to the IO result writer),
  and representation-mode branching becomes explicit typed dispatch rather
  than scattered boolean helpers. PSO dynamics, defaults and accepted modes
  are unchanged; fixed-seed state/digest and result regression tests protect
  the refactor.

## 7. `io`, `report`, `app` (rev 3 retained)

**IO boundary (Phase 5.8):** `gallop.io` owns all external format reading and
writing — PXRD data, DASH/Gaussian Z-matrices, CIFs and result/trajectory
outputs — and may import pydantic. `PxrdData` is a validated pydantic model
(with concise field/model validators replacing the manual `__post_init__`
validation farm); parser classes in each format module return `PxrdData`
directly with file/line validation errors and no raw-dictionary loader/adaptor
layer; other external IO records use pydantic validation where needed.
`report/` keeps only rendering/visualisation; internal runtime `Settings` /
`RunResult` state stays pydantic-free and converts once at the IO boundary.
Space-group setting information is preserved at this boundary rather than
coerced to a default ITA setting: DASH `.sdi` keeps the IT/setting token
(including non-standard `14:b1`/`14:3` forms), and CIF records keep the H-M
name, Hall symbol, setting and explicit symmetry operations for core
conversion; unknown settings fail clearly.
CIF reading and writing use **gemmi>=0.7.5** (core dependency; PyPI 0.7.5
verified: Python >=3.9, win_amd64 wheels cp39–cp314 including cp314t, no win32
wheels, MPL-2.0/LGPLv3; project is Python >=3.11 64-bit Windows). The CIF
reader parses gemmi blocks/loops into the pydantic IO model (cell, space group,
atoms, occupancies, displacement factors, ESDs; pymatgen only builds core
`Lattice`/`SpaceGroup` where needed), replacing manual CIF parsing; the CIF
writer is a small typed gemmi Document/Block/loop serialiser rather than manual
string templates. Round-trip/schema tests replace brittle whitespace checks.
`add_data` raises `UnknownSourceError`; the optimiser's best-result CIF
writer (`Swarm.get_CIF_of_best`) moves into the IO result writer; `.gpx` pickle trust boundary
documented in UI text and docstrings (F32). `report/` = moved code only.
Streamlit moves to `app/streamlit/` with the `RunSettings`/`UIState` split as
the entire semantic change; the 15-tuple `get_files` contract is pinned by one
test and otherwise untouched.

## 8. Dependencies and import contracts

```toml
[project]
requires-python = ">=3.11"
dependencies = [
    "gemmi>=0.7.5",  # CIF read/write; verified win_amd64 wheels cp39-cp314 (no win32), Python >=3.9, MPL-2.0/LGPLv3
]

[project.optional-dependencies]
cuda = [
    "triton==3.3.*; sys_platform != 'win32'",
    "triton-windows==3.3.*; sys_platform == 'win32'",
]
ui = ["streamlit>=1.45.1", "pandas", "matplotlib", "altair<5", "mpld3", "py3dmol"]
```

**GEMMI (Phase 5.8).** Use gemmi for CIF reading/writing behind the IO
boundary only (not core/optim). Dependency spec `gemmi>=0.7.5`; refresh
`uv.lock`; add a Windows 64-bit install/smoke check in CI. Verified against
PyPI gemmi 0.7.5: `requires_python >=3.9`, `win_amd64` wheels for cp39, cp310,
cp311, cp312, cp313, cp314 and cp314t, sdist available, MPL-2.0/LGPLv3; no
win32 wheels (32-bit Windows is unsupported). Gemmi simplifies CIF
serialisation/parsing and removes fragile hand-written CIF templates; keep
GALLOP data names, ESD formatting, symmetry/atom/occupancy/DW/PO/start-time
fields and filename contracts, tested via gemmi round-trips and content
assertions rather than whitespace.

Rationale (verified against PyPI, no VM needed): the official `triton` package ships no Windows wheels; Windows coverage comes from the `triton-windows` fork, which publishes final win_amd64 wheels for 3.3.0/3.3.1 across cp39–cp313 — exactly matching torch 2.7.1's `triton==3.3.1`. The `==3.3.*` pin on **both** platforms is deliberate: the 3.3 line is the last supporting Turing (sm_75, the dev RTX 2060); anything newer risks the dev box. `uv.lock` is universal, so `uv lock` on Linux resolves the Windows markers too — commit the lock, then `uv sync --extra cuda` on the Windows box. CPU-only Windows works regardless (lazy Triton imports fall back to reference). Windows validation, on the Windows box with a CUDA GPU: `tests/core/test_backends.py` (`triton`), `tests/optim/test_local.py` (CUDA `triton`), `final_bench.py`, and the §10 bands — kernel execution itself cannot be verified from Linux.

**Version policy.** GPU stack pinned, everything else floats: `torch`/`triton`/`triton-windows` stay at the validated lines (GPU floor sm_75; revisit trigger is hardware change, not calendar) because the numerical core is validated as a unit — specific torch, specific triton codegen, specific arch — and moves as a unit or not at all. All other dependencies float under `uv.lock` + CI. Rationale: the fused path bypasses everything upstream torch/triton upgrades improve (Inductor, SDPA, cudagraphs), post-3.3 triton drops older archs (upgrading removes hardware rather than speeding it), and GPU-aware install-time selection is rejected as mechanism-exceeding-payoff (markers can't see GPUs; a supported version range would multiply the validation matrix for ~zero gain).

`triton` is required by **no** import path except `core/backends/*`, which is
imported lazily by the dispatchers. `matplotlib`/`pandas`/`monty` move to the
correct extras or behind lazy imports (F27) in the same phase that introduces
the extras — never before (rev 3 ordering note stands). `import-linter`
contracts, enforced in CI:

- `io` and `config` are the permitted pydantic boundaries (`pydantic_settings`
  only in `config`); pydantic validators replace hand-written validation farms
  for external IO records.
- `core` may not import `config`, `io`, `app`, `report`, `pydantic`,
  `pydantic_settings`, or read `os.environ` (config and typed IO data flow in
  as arguments; any narrow core→io edge is documented and reduced as readers
  move into IO).
- `core/backends` alone may import `triton`, and only inside functions or the
  two backend modules — never at `gallop/__init__` or dispatcher module top
  level in a way that hard-fails without it.
- `optim` (including `Swarm`) may not import `pydantic`, `app`, or `triton`, and may not read `os.environ`: PSO flags arrive via `Settings`, same rule as backend selection.
- `api` may import `config`, `core`, `io`, `optim` (it owns the conversion).

## 9. Errors, logging, determinism

- Exceptions replace `assert`/`exit()`/`print` for user-facing failures:
  `GallopError`/`UnknownSourceError` (`gallop/errors.py`) and
  `BackendUnavailableError` (explicit backend + incapable input in
  `core/backends/selector.py`). *Errata:* the reserved
  `SGNotSupportedError`, `FragmentGeometryError` and `TopologyChangedError`
  classes were deleted in the final audit remediation; current code fails loud
  with explicit `ValueError`/domain errors where appropriate.
- `logging.getLogger(__name__)` everywhere in `src/gallop` (including
  Streamlit modules — never `print`); one log line per process for backend
  selection at `INFO`, per-call fallbacks at `WARNING`. Promoted CLI tools may
  print command output; package code may not, enforced by an AST gate and the
  Ruff `T20` rule with no package exemptions. The `reporter`
  callback carries progress to UIs.
- Determinism: tolerance-based verification only (C6 stands, strengthened by
  HANDOVER's trajectory-divergence finding — see §10). `PYTHONHASHSEED` fixed
  for real (F24). No acceptance criterion anywhere asserts bitwise equality
  across backends, devices, or runs.

## 10. Numerical verification contract

Per-backend golden fixtures (reference + fused; compile tier recorded where exercised) with metadata: git SHA, seed, dtype, device, backend, `torch_version`, `triton_version`, `cuda_arch` (`"cpu"` for the reference path or `sm_XY` for CUDA), `resolved_dispatcher` (`"reference"` or `"fused"`), environment flags and shape/dtype maps; identity-exercising fixtures also record `identity_original_max_rel_error`. These fields are present in the committed fixtures and written by `tests/tools/generate_baselines.py`. Quantities and gates:

| Quantity | Gate (float32) | Notes |
|---|---|---|
| Chain forward vs reference | rel ≤ 1e-5 | values ~O(1); HANDOVER measured 6.2e-6 |
| Chain torsion grads (weighted) | rel ≤ 5e-5 | non-uniform `grad_out` mandatory — unweighted checks are banned by policy |
| Intensity forward vs ITA branch (allowed mask) | rel ≤ 2e-4 | HANDOVER measured ≤1.1e-4; allowed-mask derivation per testing plan §4.2.1 |
| Intensity weighted grads | rel ≤ 1e-5 | measured ≤3.2e-6 |
| χ² identity vs original | rel ≤ 1e-6 + best-50 ranking identical | measured 2.2e-7 |
| End-to-end χ² / grads | rel ≤ 1e-6 / 2e-4 | measured 3.3–8.8e-7 / 0.7–1.9e-4 |
| N=1 / CIF path | rel ≤ 1e-6 | thinnest HANDOVER coverage — extra fixtures, not fewer |
| Atom-major ≡ sample-major pipeline | χ² + internal grads bitwise; external grads rel ≤ 1e-4 | measured bitwise / ~5e-5 (cuBLAS bmm noise) |
| Rigid kernels vs reference | fwd ≤ 1e-5, gquat ≤ 1e-4, gt ≤ 1e-5; e2e fwd ≤ 1e-6, ext grads ≤ 1e-4 | measured 5.2e-6 / 4.6e-5 / 2.9e-6; e2e 7.2e-7 / 2.1e-5 |
| Minimise fixtures (Phase 1.3, `compare_baselines.py`) | final external/internal/chi² and best coords rel ≤ 1e-4; best intensities ≤ 2e-4 | ad-hoc Phase 1.3 gates, not §10 kernel gates; promote/document in Phase 2 tests, never widen silently |

**CUDA non-determinism.** Every gate in the table above is a tolerance, not a
bitwise equality: CUDA reduction/GEMM ordering can vary between runs and
devices. Golden fixtures are captured and stored **per backend** (reference on
CPU; fused/compile on the recorded CUDA device) together with device, driver,
Triton/torch versions and seed metadata, and tests compare within these
tolerances on the same backend/device class — never bitwise across devices or
across runs. The only bitwise assertions are pure layout permutations (DT-3)
and other operations that are exact reorderings on identical inputs. The
best-50 ranking gate is asserted only where the score gap across the rank
boundary exceeds the tolerance; ties within tolerance are compared as a set
(or recorded as informative). Both reference and fused fixtures can therefore
be captured at small N while other GPU jobs are running: keep N modest
(≤ ~256 particles), use repo-owned example/synthetic inputs, stay well inside
free VRAM, and do not record timings during the capture.

### PSO verification contract (improvement, not equivalence)

The §0.9 rework is exempt from tolerance-equivalence and gated instead on:

- **Representation round-trips.** Angles→external/internal→angles is identity (mod period); the old sincos path stays byte-unchanged (existing SW-7/SW-8 become mode-parametrised, not rewritten).
- **Wrapped differences.** Hand-computed antipodal cases: the pull takes the short way where the chord pull vanishes — a regression test for the fixed defect, in the same spirit as the weighted-gradient rule.
- **Quaternion handling.** Sign-flip cases take the short-way pull; velocity is ⊥ q after projection.
- **Haar init.** Rotation-angle distribution matches the analytic S³ density (binned χ²/KS), and a fixed global seed reproduces the initial swarm exactly — documenting the fix over the unseeded LHC (verify, don't assume, the base plan's SW-2 determinism claim).
- **Convergence non-regression (release gate, not CI).** N seeds × packaged examples: iterations-to-χ²-threshold and final best-χ² equal-or-better with flags on vs off. This gate — run manually and recorded — is the acceptance for keeping the new defaults (provisional q10 clamp plus the wrap/quat/Haar/ASU bundle; revisit after refactor).

Trajectory divergence over hundreds of iterations is expected chaos: convergence
is asserted as distributions/improvement over seeds, never as trajectory
equality. Benchmarks (fresh-process, medians, N=10⁴) stay out of CI; CI asserts
correctness and structure only.

## 11. Open decisions for the maintainer

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| D1 | Fragment-cache ownership: harden module key in place vs move to Runner now | Harden key now (cheap), move ownership in Phase 6/7 | Phase 2 test names |
| D2 | Layout threading: explicit arg on internal calls (proposed) vs `ChisqdInputs.layout` only | Explicit arg + the `ChisqdInputs.layout` field mirrors it; conversion points enumerated in §3.3 | Phase 6 |
| D3 | `NewType` unit markers: drop (proposed) vs keep at scalar boundaries | Drop; no covered bug class | Phase 5 |
| D4 | `beartype` enforcement in the fused loop | Measure in Phase 7, lock in Phase 9; default on for reference paths | Phase 7 |
| D5 | Keep the `torch.compile` intensities tier? | Keep until Phase 9 measurement; if Triton-on-CUDA + reference-on-CPU cover everything measurably, delete it — three tiers are two too many as a permanent state | Phase 9 |
| D6 | Cache bounds (`_MAX_STATIC=4`, `_MAX_CACHED=8`) | Keep until a workload evicts; bound sizes get a comment citing this doc | Nothing |
| D7 | Triton floor version + supported arches for CI | Pin the 3.3 line both platforms (`triton` / `triton-windows ==3.3.*`); GPU floor sm_75 documented; revisit only on hardware change (see §8) | Phase 3 |
| D8 | SG 88/148 authority (branch setting vs fallback) | *No recommendation* — needs domain adjudication; the SG-verdict gate (plan Phase 1/8) is the mechanism | Phase 8 |
| D9 | D11 single-crystal profile skip: intentional? | Assert-or-xfail per answer | Phase 2 |
| D10 | Angle-restraint UI format 5- vs 6-field (D26) | Needs dashboard-source answer | Phase 5 |
| D38 | PSO defaults: keep the new wrap/quat/Haar behaviour? | Provisionally adopted q10 clamp + WRAP/QUAT/HAAR/ASU, PERM off; revisit after refactor | Phase 1 gate, removal Phase 9 |
| D39 | `uv.lock` CUDA 11→12 bump vs `pyproject.toml` win32 `cu118` index pin | Reconcile (pin or lock must agree); check Windows/CPU CI images | Phase 3 |

## Appendix A — Disposition of rev-3 §6 items

Unchanged: hard break, pydantic-at-edges (+backend fields), `RunSettings`/
`UIState` split, `Restraint` union, `RunRequest`/`RunSummary`, `RunResult`,
parser registry + `PxrdData`, `Runner` + multigpu-as-backend, device
policy, report split, app extraction, import-linter-as-test, version
single-sourcing, `ui` extra ordering. Amended: §6.6 JIT edge → §3 (backend
edge); C3 dispatch rule → §3.1 predicates (compile tier only); Phase 7 →
Phase 8 gated retirement; jaxtyping-always-on → conditional (D4); NewTypes →
dropped (D3); `ChisqdInputs` → §5 contract with layouts and normalisation.
Superseded visuals: the §3.1 import-direction diagram gains `core/backends/`
and the `api→config→optim/core` conversion arrow for backend fields. PSO rework: §0.9 ground truth, §4 config rows, §10 contract, D38 gate; its layout is decomposed into focused `optim/swarm*.py` modules in Phase 6.5 while keeping the public `Swarm` facade and dynamics unchanged.
