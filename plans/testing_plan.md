# GALLOP — pytest testing plan

**Status:** draft for review (no test code written yet)
**Branch:** `development`
**Scope owner:** Mark Spillman
**Goal of this document:** triage the GALLOP codebase, identify the functions that need tests before/while the library is updated, and specify a pytest-based plan that (a) captures the *current* behaviour as a safety net and (b) gives independent correctness evidence where cheap oracles exist.

---

## 1. Purpose and framing

GALLOP is about to undergo a wider library update. Before that happens we want a test suite that:

1. **Pins current behaviour** (characterisation / golden tests) so that unintended behaviour changes during refactoring are visible immediately.
2. **Proves correctness where an independent oracle exists** (symmetry fallback path, analytic geometry, pymatgen, closed-form chi²) rather than only pinning whatever the code happens to do.
3. **Runs fast and headless by default** (CPU, no Streamlit, no GUI) with heavier GPU/multiprocessing/full-run tests opt-in via markers.
4. **Documents known quirks and suspected defects** as explicit tests, so the update either preserves them deliberately or fixes them knowingly.

This plan does not propose fixes. Candidate defects found during triage are listed in §9 and should be pinned with `xfail`/characterisation tests, not silently corrected.

---

## 2. Scope

### In scope (core library)

| Module | Role |
|---|---|
| `gallop/z_matrix.py` | Z-matrix parsing, H-stripping, internal→Cartesian (NumPy) |
| `gallop/structure.py` | `Structure` container, data loading, intensity prefix generation, restraints |
| `gallop/intensities.py` | Structure-factor/intensity calculation, space-group fast paths, March–Dollase |
| `gallop/zm_to_cart.py` | Torch internal→Cartesian (NeRF), quaternions, asymmetric-unit assembly |
| `gallop/tensor_prep.py` | Conversion of `Structure` state into tensors |
| `gallop/chi2.py` | Intensity and profile chi² |
| `gallop/optim/restraints.py` | Distance/angle/torsion penalties |
| `gallop/optim/local.py` | LR schedules, loss functions, `minimise`, `find_learning_rate` |
| `gallop/optim/swarm.py` | Particle swarm (positions, velocities, updates, CIF export) |
| `gallop/optim/__init__.py` | `seed_everything` |
| `gallop/files/*` | DASH / GSAS-II / TOPAS / SHELX readers, CIF writing, animation export |
| `gallop/multiGPU.py` | Multi-GPU orchestration and result merging |
| `gallop/cli.py` | Entry point (`gallop-ui`) |
| `gallop/streamlit_utils/*` | Streamlit UI helpers: settings widgets, structure/swarm setup, upload/zip/download handling, plots — **lower priority** (§7.19–§7.24, Phase 6) |
| `gallop/gallop_streamlit.py` | The Streamlit app itself: page config plus the orchestration loop — **lower priority** (§7.24, Phase 6) |

### Out of scope

* Any behavioural change to the library or the UI.
* Browser-level UI testing: no Selenium/Playwright, no screenshot or visual-regression testing, no manual test scripts. Streamlit's own headless harness (`streamlit.testing.v1.AppTest`, present in the pinned streamlit 1.45.1) is the ceiling.
* Multi-GPU orchestration *through the UI* (the `torch.multiprocessing` pool inside the app loop) — core-level coverage stays in MG-1…MG-4.

### Boundary cases (deferred, flagged for later)

* UI logic is now **in scope but low priority** (§7.19–§7.24, Phase 6). The two highest-value pieces — `settings.get_all_settings` (schema contract) and `structure.get_minimiser_settings` (settings → `minimise` kwargs, restraint string parsing) — are pure functions taking plain dicts, so they are tested directly without rendering any widget. If the update later extracts them into a core module, those tests move unchanged.
* `files.save_animation_from_trajectory` writes py3Dmol HTML. UI-adjacent but it does produce files; P3 smoke test only.
* `streamlit_utils.instructions` is currently **unreachable** — its call site is commented out in `gallop_streamlit.py:29-30` — so it is not tested (see D29).

---

## 3. Current state (triage summary)

### 3.1 Code inventory

```
gallop/optim/local.py        818   gallop/structure.py        781
gallop/optim/swarm.py        600   gallop/tensor_prep.py      583
gallop/zm_to_cart.py         534   gallop/intensities.py      508
gallop/files/__init__.py     477   gallop/z_matrix.py         467
gallop/files/dash.py         294   gallop/gallop_streamlit.py 245
gallop/files/gsas.py         224   gallop/files/topas.py      145
gallop/chi2.py               212   gallop/files/shelx.py      125
gallop/multiGPU.py           164   gallop/optim/restraints.py  88
gallop/cli.py                 23   gallop/optim/__init__.py    42
                          total ~7.7k lines of library code
```

Plus the UI layer, now in scope at lower priority:

```
gallop/streamlit_utils/settings.py   456   sidebar widgets, settings load/save
 gallop/streamlit_utils/structure.py  273   Structure/Swarm setup, learning-rate finder UI
 gallop/streamlit_utils/__init__.py   254   sidebar assembly, info tables, results browser
 gallop/gallop_streamlit.py           245   the app: page config + main GALLOP loop
 gallop/streamlit_utils/files.py      223   upload handling, zip packaging, download links
 gallop/streamlit_utils/plots.py      119   Altair swarm plot, py3Dmol structure, profile plot
                          total ~1.6k lines of UI code
```

UI-specific observations that shape Phase 6:

* **Streamlit's headless test harness is available.** `streamlit.testing.v1.AppTest` exists in the pinned streamlit 1.45.1, so the app can be driven without a browser. This is the basis for APP-1…APP-5.
* The UI contains **no algorithmic logic of its own** apart from three pure mapping functions (`settings.get_all_settings`, `structure.get_minimiser_settings`, `structure.get_swarm`) plus several pure string/name helpers. That is why UI coverage is mostly cheap unit tests plus a small number of AppTest smokes.
* The UI **writes to the process CWD**: uploaded files are saved by filename, `GALLOP_results/<date>/` zips are created, and `plot*.cif`, `plot*_anim.html`, `*_chisqd_*` and `<name>_GALLOP_Settings.json` are created and deleted there. Every UI test must run under `monkeypatch.chdir(tmp_path)`.
* A settings-schema probe (2026-09-21) confirmed that every `all_settings["…"]` key read anywhere in `gallop/` is either assigned by a settings function or present in `Default.json`, with `PO_axis` explicitly guarded at `settings.py:180-183`. That passing state is worth pinning (SET-4, SFL-6) so the update cannot silently break it.

Observations that shape the plan:

* **No tests, no CI, no pytest configuration exist** anywhere in the repo (verified: no `tests/`, no `conftest.py`, no `[tool.pytest]` in `pyproject.toml`).
* Heavy use of `@torch.jit.script`, which compiles at import time. Signature changes during the update will fail loudly at import — a fast smoke test in Phase 0 catches this.
* Numerical core is written for float32 on GPU; the same code runs on CPU, so the large majority of the suite can be CPU-only.
* Several functions mutate the `Structure` in place (`ignore_H_atoms`, `degrees_of_freedom`, `position_indices`, `total_*`, `fs`, `prefix`, `dwfactors*`). Tests must not share `Structure` instances between test cases.
* `import gallop` pulls in `matplotlib` (via `optim/local.py`) and `py3Dmol`/`monty` (via `files/__init__.py`). See §9 D16/D17 for dependency-declaration gaps.
* `gallop/zm_to_cart.py` contains **duplicate definitions** of `zm_to_cart_writer` (lines 270 and 400) and `unrolled_module_writer` (lines 311 and 441). Only the later definitions are live. Any test of the code-generator must target the live ones, and the dead pair should be recorded as a refactor hazard (D3).

* The 22 hard-coded space-group branches in `intensities.calculate_intensities` have now been **empirically probed against the symmetry-expansion fallback** (`sg_oracle_probe.py`, §4.2.1): 20 of 22 agree exactly on allowed reflections; SG 5 additionally returns non-zero for systematically absent reflections (D20); SG 88 and SG 148 disagree on allowed reflections (D21, D22). This turns INT-3 from an assumption into a measured claim.

### 3.2 Existing test data (`gallop/example_data/`)

| File(s) | What it gives us | Notes |
|---|---|---|
| `Famotidine.sdi/.hcv/.tic/.dsl/.pik/.xye` | Complete DASH Pawley dataset | SG 14 (P2₁/c), 227 peaks, 23 069 profile points, λ = 1.54056 Å, Pawley χ² = 5.24 |
| `Verap.*` (same 6 files) | Second DASH dataset | Useful as a second SG/data-shape fixture |
| `FOGVIG03_1.zmatrix` | 35-atom ZM, 15 H, several refinable torsions | Used in the README example (flexible ZM) |
| `CURHOM_2_13_tors.zmatrix` | 72-atom ZM, 13 refinable torsions, has H | Large flexible ZM |
| `CURHOM_1.zmatrix` | Single-atom ZM | Exercises the `degrees_of_freedom == 3` path |
| `Reference for datasets.txt` | Provenance (powderdata.net) | — |

**Fixture gaps** (must be synthesised, see §6):

* No GSAS-II `.gpx` file → `files/gsas.py` untestable against real input.
* No TOPAS output file → `files/topas.py` untestable against real input.
* No SHELX `.ins`/`.hkl` pair → `files/shelx.py` untestable against real input.
* No CIF → `files.get_CIF_atomic_coords_and_species`, `Structure` CIF path and `chi2.get_chi2_from_CIF` untestable.
* No DASH `.dbf` (Mogul MDB) file → `Swarm.get_initial_positions(MDB=...)` branch untestable without a synthetic fixture.
* No golden/baseline outputs of any kind.
* **No UI fixtures**: no `AppTest` harness helper, no duck-typed uploaded-file object, no complete `all_settings` factory deriving from `Default.json`, and no schema snapshot. All added in Phase 6 (§6).

### 3.3 Environment

* `requires-python >= 3.11`; the dev machine has Python 3.12.3 and an RTX 2060 (6 GB) with driver 595.
* Dependencies are managed with `uv` (`uv.lock` present, no `.venv` yet). The lock resolves `torch 2.7.1+cu118` for Linux/Windows and PyPI torch elsewhere.
* **Environment install is deliberately deferred** (owner will install separately). This plan assumes the eventual command will be `uv sync` plus test-only extras.
* `pytest` is **not** currently declared anywhere; it will need adding to `[dependency-groups].dev` (see §5.3).

---

## 4. Test strategy

### 4.1 Three layers

| Layer | Purpose | Characteristics |
|---|---|---|
| **A. Unit / characterisation** | Pin exact behaviour of pure functions; catch refactor regressions | Tiny hand-built inputs, CPU, no I/O, milliseconds, exact or tight-tolerance assertions, `characterisation` marker where the value is "whatever the code does today" |
| **B. Oracle-backed correctness** | Independent evidence the maths is right | Cross-checks: hard-coded space groups vs symmetry-expansion fallback; analytic geometry for restraints; closed-form chi²; NumPy NeRF vs Torch NeRF; quaternion orthonormality; pymatgen comparisons |
| **C. Integration smoke** | The modules work together on real shipped data | Famotidine + FOGVIG03 ZM, small particle counts, few iterations, `save_CIF=False` except where CIF output is the thing under test |

The default `pytest` invocation runs A + B + fast C. Layer C tests that cost more than ~2 s are marked `slow`; anything requiring CUDA is marked `gpu`.

### 4.2 Oracles per domain

| Domain | Oracle | Notes |
|---|---|---|
| Space-group intensities | **Symmetry-expansion fallback** in the same module: expand the asymmetric unit with the space-group affine matrices and evaluate the general P1/P-1 structure factor, then compare with the hard-coded International-Tables branch. Compare **only on reflections that are not systematically absent**, deriving allowedness from the fallback itself over ≥3 random coordinate sets — hand-written parity rules are incomplete (I4₁/a has 00l conditions beyond h+k+l even) | The single highest-value oracle in the plan, and now a measured one (§4.2.1): **20 of the 22** hard-coded branches agree with the fallback to ~1e-15 on allowed reflections. SG 5 agrees on allowed h+k even reflections but returns non-zero for absent h+k odd ones (D20). SG 88 (I4₁/a) and SG 148 (R-3) disagree even on allowed reflections (D21, D22), so they must be pinned as expected-mismatch characterisations, not equalities |
| Internal→Cartesian (NeRF) | NumPy implementation in `Z_matrix.zm_to_cart` vs `@torch.jit` `zm_to_cart.zm_to_cart`; plus invariants (bond lengths/angles preserved, batch consistency) | Two independent implementations of the same algorithm already exist in the repo — free cross-check |
| Quaternion→rotation | Orthonormality (`RᵀR = I`), `det(R) = +1`, identity quaternion, `scipy.spatial.transform.Rotation` cross-check (scipy is already a dependency) | |
| Scattering factors | Independent NumPy reimplementation from `atomic_scattering_params.json` / `neutron_scattering_length.json`; physical limits: `f(s→0) → Z`, monotonic decay for X-rays, electron factors via Mott–Bethe `0.023934·(Z − f_X)/s²`, Debye–Waller attenuation `exp(−B·s²)` | |
| chi² | Closed-form evaluation on 2–3 peak toy matrices; scale-invariance of the optimal scaling factor; perfect-match → 0 | |
| Restraints | Analytic distances/angles/torsions from explicit Cartesian coordinates | |
| LR schedules | Closed-form piecewise expressions, evaluated independently in the test | |
| Swarm | Seeded RNG + hand-computed single-particle velocity update | |
| File readers | Shipped DASH files for `dash.py`; synthetic minimal files for GSAS/TOPAS/SHELX; round-trip through writers where possible | |
| CIF writer | Parse the written CIF back with pymatgen `CifParser` and compare structure/cell/symmetry | Round-trip oracle, avoids brittle string assertions |
| `Structure` JSON | `to_json` → `from_json` → compare all arrays/attributes | Used by `multiGPU` and settings persistence, so worth pinning |
| Streamlit UI | Three independent angles: (1) **pure-function extraction** — `get_all_settings`, `get_minimiser_settings`, `get_swarm`, `get_name`, `get_itertext`, `get_zipname` take plain dicts/strings and can be asserted exactly; (2) **`streamlit.testing.v1.AppTest`** — run the real app headlessly, set widgets by key/label, assert rendered elements, file side-effects and error messages; (3) **schema contract** — every `all_settings["…"]` key read in the codebase must exist in `Default.json` or be assigned by a settings function | AppTest is available in the pinned streamlit. Widget-level assertions are the brittle part across Streamlit versions, so assert *behaviour* (returned values, exceptions, files written) rather than exact markup wherever possible |

#### 4.2.1 Empirically validated space-group branch status

Probe: `sg_oracle_probe.py` (repo root — throwaway audit evidence, to be promoted to `tests/tools/` when scaffolding starts). Run with `.venv/bin/python sg_oracle_probe.py`.

Method: for each space group, take the affine matrices from pymatgen `SpaceGroup.from_int_number(n)`, random asymmetric coordinates (3 atoms) and random positive scattering factors, build the full-cell prefix in the op-major/atom-minor order that `Structure.get_expanded` and `get_symmetry_equivalent_points` produce, filter out systematically absent reflections (identified by the fallback over three random coordinate sets), then compare `calculate_intensities` against `get_symmetry_equivalent_points` + `intensities_from_full_cell_contents`.

The probe supplies scattering factors directly instead of generating them via `generate_intensity_calculation_prefix`, so it isolates the IT equations from prefix generation and can run today, before the fixtures exist.

| Result | Space groups | Meaning for INT-3 |
|---|---|---|
| Exact agreement on allowed reflections (rel. dev ≲ 1e-14) | 1, 2, 3, 4, 7, 9, 11, 12, 13, 14, 15, 18, 19, 29, 33, 60, 61, 62, 92 | Direct equality assertion |
| Agrees on allowed reflections, **non-zero on forbidden ones** | 5 (C2) | Assert equality on the allowed set; pin the current non-zero behaviour on the forbidden set as a documented quirk (D20) |
| **Disagrees on allowed reflections** | 88 (I4₁/a), 148 (R-3) | Cannot serve as an equality oracle today. Pin the disagreement (D21/D22) and refer to the author whether the branch or the pymatgen setting is authoritative |
| No hard-coded branch (fallback only) | 167, 194, 225, and every other SG number | Use to exercise the fallback path; self-consistent by construction (verified for 24–192 symmetry operations) |

Consequence for the plan: INT-3's oracle covers **20 of 22** branches, not 22. §8 Phase 1, §11.4 and INT-3 have been corrected accordingly.

**Phase 1.4 addendum (worktree):** a fused-vs-branch-vs-fallback comparison was run in Phase 1.4 on small synthetic inputs: the fused kernel reproduces the fallback for all 22 (max rel 4.1e-6), matches the branch on allowed reflections for 20/22, and mismatches SG 88/148 (~1 / ~8.8), so the HANDOVER §4 22/22 claim is not reproduced by current code. 19 branches are recorded `verified_equal`; SG 5/88/148 await maintainer adjudication before Phase 8, with INT-3a–c pinned in `tests/core/test_intensities.py`.

### 4.3 Determinism, dtypes, tolerances

* Every stochastic test calls `gallop.optim.seed_everything(seed)` (plus `np.random.seed`) and passes an explicit `device=torch.device("cpu")`.
* Unit tests use `dtype=torch.float64` where the JIT functions allow it (most are dtype-generic) to tighten tolerances; integration tests stay `float32` to match production.
* Tolerances: exact for integer/shape/index assertions; `rtol=1e-5, atol=1e-8` for float64 unit maths; `rtol=1e-4, atol=1e-6` for float32 golden baselines; `rtol=1e-3` for anything involving long reductions or `float32` sums.
* CUDA is **not** bit-deterministic. GPU tests assert structure/shape/ranges or loose tolerance, never exact golden equality.

### 4.4 Baseline (golden) policy

* Golden values are generated by `tests/tools/generate_baselines.py` from the *current* (pre-update) code: numeric arrays are committed as `tests/fixtures/*.npz`, scalar/metadata records as `tests/baselines/*.json` (gallop version, git SHA, seed, dtype, device, backend, Triton/torch versions, env matrix, `n_reflections`, particle count). Fixtures are **per backend** (reference CPU; fused/compile CUDA) and compared with the tolerances in target §10 — never bitwise across devices/runs; CUDA non-determinism means a GPU fixture is a tolerance reference, not an equality target.
* Each baseline file is small and diffable; arrays are stored as nested lists rounded to a documented number of significant figures.
* Tests that consume baselines are marked `regression_baseline` so the update can run `-m "not regression_baseline"` while intentionally changing numerics, then regenerate and review the diff.
* Baselines to capture in Phase 3 (see §8):
  1. `Z_matrix.zm_to_cart` coordinates for all three shipped Z-matrices.
  2. Intensity prefix arrays (`Structure.fs`, `Structure.prefix`) for Famotidine at a fixed reflection subset, X-ray/neutron/electron.
  3. `calculate_intensities` output for one representative hard-coded SG and one fallback SG at fixed random coordinates.
  4. `calc_int_chisqd` / `calc_prof_chisqd` for a fixed toy dataset.
  5. One `local.minimise` run (fixed seed, CPU, `n_samples≈32`, `n_iterations≈25`) — external/internal/chi₂ arrays.
  6. `Swarm.get_initial_positions` for fixed seed (latin + uniform) — array shapes and a checksum of values.

---

## 5. Proposed layout and tooling

### 5.1 Test tree

```
<repo>/
├── src/
│   └── gallop/                     # package (src-layout)
└── tests/                          # mirrors src/gallop/
    ├── conftest.py                 # shared fixtures, markers, cwd handling
    ├── test_import_smoke.py
    ├── test_cli.py
    ├── api/                        # mirrors src/gallop/api/
    │   ├── test_runner.py
    │   ├── test_results.py
    │   └── test_multigpu.py
    ├── config/                     # mirrors src/gallop/config/
    │   ├── test_settings.py
    │   └── test_restraints.py
    ├── core/                       # mirrors src/gallop/core/
    │   ├── test_crystal.py
    │   ├── test_fragments.py       # was test_z_matrix.py
    │   ├── test_geometry.py        # was test_zm_to_cart.py
    │   ├── test_intensities.py
    │   ├── test_chisqd.py          # was test_chi2.py
    │   ├── test_chisqd_inputs.py   # was test_tensor_prep.py
    │   ├── test_restraints.py
    │   ├── test_scattering.py
    │   ├── test_device.py
    │   └── test_backends.py
    ├── io/                         # mirrors src/gallop/io/
    │   ├── test_dash.py
    │   ├── test_cif.py
    │   ├── test_gsas.py
    │   ├── test_topas.py
    │   └── test_shelx.py
    ├── optim/                      # mirrors src/gallop/optim/
    │   ├── test_local.py
    │   ├── test_swarm.py
    │   ├── test_restraints.py
    │   ├── test_schedules.py
    │   ├── test_seeding.py
    │   └── test_permutation.py
    ├── report/                     # mirrors src/gallop/report/
    │   ├── test_cif.py
    │   ├── test_viz.py
    │   └── test_trajectory.py
    ├── app/                        # mirrors src/gallop/app/ (Phase 10 UI pins)
    ├── data/                       # shared, non-mirrored synthetic fixtures
    │   ├── README.md               # provenance + repo-owned-data policy
    │   ├── cif/                    # small CIFs (synthetic, hand-written)
    │   └── gsas/ topas/ shelx/ zmatrix/ dash/   # synthetic parser inputs
    ├── fixtures/                   # npz golden arrays (Phase 1.2/1.3)
    ├── baselines/                  # json metadata/scalars (Phase 1.2/1.3)
    └── tools/                      # shared validation/benchmark tools (not mirrored)
        ├── generate_baselines.py
        └── ... (promoted harness)
```

**Test layout rule:** every test file mirrors the `src/gallop/` directory and
module it tests (`src/gallop/io/dash.py` ↔ `tests/io/test_dash.py`,
`src/gallop/core/chisqd.py` ↔ `tests/core/test_chisqd.py`). Modules that live
at the package root (`cli.py`, `__init__.py`) get top-level tests
(`tests/test_cli.py`, `tests/test_import_smoke.py`). Shared infrastructure
(`tests/tools/`, `tests/data/`, `tests/fixtures/`, `tests/baselines/`) is not
mirrored. **Pytest collection policy:** mirrored dirs repeat basenames
(`test_restraints.py` in config/core/optim; `test_cif.py` in io/report) →
`--import-mode=importlib` or `__init__.py` per dir; `norecursedirs` excludes
`tests/tools` (its `repro/test_triton_zm.py` must not be collected);
`conftest.py` inserts repo root (later `src/`) at `sys.path[0]` and asserts
`gallop.__file__` resolves inside the repo (the shared venv's editable install
currently points at the main checkout). The package moves to `src/gallop/` in the Phase 4 layout commit; the
Phase 2 scaffold creates this tree ahead of that move and retargets imports in
Phase 4. Test functions are named `test_<behaviour>[_<condition>]` and have
substantive self-contained docstrings describing the behaviour and domain
context, parametrised over backend/dataset/flag modes. Do not put internal
plan IDs or defect numbers in test names, docstrings, comments, or non-plan
docs: describe the domain behaviour directly so the code is understandable
without `plans/`. Every function, method, fixture, helper, and nested function
— production and test code alike — must have a docstring and full type
annotations on all parameters and return values (`-> None` for no return;
precise domain types where practical, `typing.Any`/`collections.abc.Callable`
only when genuinely dynamic). New code is typed as written; existing active
code is backfilled; the historical `tests/tools/repro/` archive is exempt.

Shipped example data is referenced through a `DATA_DIR` constant resolved from `os.path.dirname(gallop.__file__)` so tests run from any working directory (unaffected by the src-layout move).

### 5.2 Markers

```python
# registered in pyproject.toml, enforced with --strict-markers
gpu                # requires a CUDA device (auto-skipped when unavailable)
slow               # > ~2 s, or large particle/reflection counts
integration        # spans multiple core modules with real data
characterisation   # pins current behaviour, incl. known quirks
regression_baseline# compares against tests/baselines/*
xfail_bug          # descriptive tag for tests that pin a suspected defect (see §9)
ui                 # drives the Streamlit app via AppTest or widget stubs
```

**xfail mechanics — important.** Registering `xfail_bug` in `markers=[...]` is only a descriptive tag; it does **not** make a test xfail. Every pinning test must *also* carry the built-in marker:

```python
@pytest.mark.xfail(reason="D1: n_H_connected misaligned (see testing_plan.md §9)", strict=True)
@pytest.mark.xfail_bug
def test_zm_n_h_connected_counts():
    assert zm.n_H_connected.tolist() == [0, 2, 2, 2, ...]   # documented intent
```

With `strict=True`, a pin flips to "unexpected pass" the moment the defect is fixed — exactly the signal wanted during the update. This applies to ZM-4, ST-16, OL-16 and ZC-10, and to the new D20–D22 pins. `xfail_bug` stays useful purely for selection: `pytest -m xfail_bug`.

Default `addopts` should deselect nothing (so CI catches everything CPU-safe) but the recommended local command is:

```bash
uv run pytest -m "not gpu and not slow"
```

### 5.3 Configuration to add (no test code yet)

`pyproject.toml:59-62` **already defines** `[dependency-groups] dev = ["ipykernel>=6.29.5"]`. Merge the test extras into that existing table — do not add a second `dev` key, which TOML would reject.

```toml
[dependency-groups]
dev = [
    "ipykernel>=6.29.5",
    "pytest>=8",
    "pytest-cov>=6",
    "pytest-xdist>=3",   # optional, for parallel runs
]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = [
    "gpu: requires a CUDA device",
    "slow: takes more than a couple of seconds",
    "integration: multi-module test using shipped data",
    "characterisation: pins current behaviour",
    "regression_baseline: compares against committed golden data",
    "xfail_bug: pins a suspected defect",
    "ui: drives the Streamlit app via AppTest or widget stubs",
]

[tool.coverage.run]
source = ["gallop"]
omit = ["gallop/streamlit_utils/*", "gallop/gallop_streamlit.py"]
```

`tests/conftest.py` adds an automatic skip for `gpu`-marked tests when `torch.cuda.is_available()` is false.

---

## 6. Fixtures

| Fixture | Scope | Content / purpose |
|---|---|---|
| `zm_single_atom` | function | `CURHOM_1.zmatrix` → DoF 3, no H |
| `zm_rigid` | function | ZM with 0 refinable torsions and >1 atom (derive from FOGVIG03 by zeroing torsion flags in a synthetic copy) → DoF 7, `init_cart_coords` path |
| `zm_flexible` | function | `FOGVIG03_1.zmatrix` → DoF 7 + n_torsions |
| `zm_large_flexible` | function | `CURHOM_2_13_tors.zmatrix` → multi-fragment / 13 torsions |
| `dash_structure` | function | `Structure(ignore_H_atoms=True)` + Famotidine DASH data + one ZM; **function-scoped** because `minimise` mutates it |
| `verap_structure` | function | Same with `Verap.*` (second SG/data shape) |
| `toy_pawley` | session | Small deterministic dataset: ~20–40 hkl, symmetric positive-definite inverse covariance matrix, positive intensities; lets chi²/optimiser tests run in milliseconds without 227 reflections |
| `toy_structure` | function | Minimal `Structure` built around `toy_pawley` + small ZM(s) |
| `sg_structure(sg_number)` | function | Parametrised factory: a `Structure` with `space_group`, `affine_matrices`, `hkl` and both intensity prefixes for an arbitrary SG number. Needs no DASH data, so the INT-3 family can run in Phase 1 — see §4.2.1 |
| `space_group_only_structure` | function | `Structure` with just `space_group`/`sg_number` set, for ST-7/ST-8 which need no data at all |
| `cif_structure` | function | `Structure` + CIF written by `DASHCifWriter` then re-read, exercising the CIF branch |
| `synthetic_gpx` | session | Pickle-built minimal GSAS-II tree with `Phases`, `Pawley ref`, `Covariance`, instrument params |
| `synthetic_topas_out` | session | Text file with cell lines, `space_group`, `gof`, peak lines containing `@`, and a `C_matrix` block |
| `synthetic_shelx` | session | `.ins` (TITL/CELL) + `.hkl` (HKLF 4, including the `0 0 0` and `99 99 99` sentinels) |
| `synthetic_dash_edge` | function | `.sdi` with a `Single Crystal` line, absolute vs relative paths, and a `.hcv` with a correlation below the cutoff |
| `mdb_file` | function | Synthetic DASH `.dbf` with one `MDB` and one `LBUB -180.00000` line |
| `tmp_cif_dir` | function | `tmp_path` + `monkeypatch.chdir` so `save_CIF_of_best_result` writes are contained and asserted |
| `app` | function | `AppTest.from_file(<packaged gallop_streamlit.py>)` with an increased `default_timeout`; used by APP-1/APP-2 |
| `app_examples` | function | An `AppTest` already switched to "Use examples" → "Famotidine form B" with tiny swarm/iteration counts, for APP-3 |
| `settings_factory` | function | Complete `all_settings` dict built from `Default.json` with per-test overrides; feeds the pure UI functions (SET-4, SST-4, SST-5) |
| `fake_upload` | function | Duck-typed uploaded-file object exposing `.name` and `.read()` for `files.get_files` / `remove_uploaded_files` |
| `app_cwd` | function | `tmp_path` + `monkeypatch.chdir` guard applied to every UI test (uploads, zips, plots, settings JSON all land in the CWD) |

Fixture rules:

* Never share a `Structure` across tests (in-place mutation).
* Any test touching `files.save_CIF_of_best_result` must `monkeypatch.chdir(tmp_path)`.
* Any test of `files/dash.read_DASH_sdi` must either pass an absolute path or chdir into the data dir, because the reader joins paths with `os.getcwd()` (D12).

---

## 7. Triage: what to test, module by module

Priority key:

* **P0** — correctness-critical, cheap to test on CPU, high regression risk during the update.
* **P1** — important, moderate setup cost or moderate risk.
* **P2** — secondary parsers/paths without shipped fixtures, or lower-frequency code.
* **P3** — GPU/multiprocessing/CLI/generator code; test last or only structurally.

### 7.1 `gallop/z_matrix.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| ZM-1 | `read_DASH_zm` (159) + `__init__` (35) | P0 | Correct element list, bond/angle/torsion values and 1-indexed→0-indexed connection shift; `occus`, `dw_factors` (first occurrence wins), `atom_names`; `coords_radians` degrees→radians; `bond_refinable_indices`/`torsion_refinable_indices` | Shipped `CURHOM_1`, `FOGVIG03_1`, `CURHOM_2_13_tors` |
| ZM-2 | `get_degrees_of_freedom` (137) | P0 | Single atom → 3/3/3/0/0; multi-atom → 7 + Σ refinable torsions, with external 7, position 3, rotation 4 | Direct arithmetic |
| ZM-3 | `remove_H_from_zm` (290) | P0 | H rows removed; `coords_no_H`/`elements_no_H`/`occus_no_H`/`atom_names_no_H` lengths; `bond/angle/torsion_connection_no_H` correctly remapped via old→new index map; `torsion_refinable_no_H` flags | Shipped ZMs with H; hand-built ZM with H in the middle and at the end |
| ZM-4 | `remove_H_from_zm` → `n_H_connected` (290) | P0 | **Pin the documented intent with `@pytest.mark.xfail(reason="D1", strict=True)` + `xfail_bug`** — see D1. Test asserts the H count per non-H atom (e.g. FOGVIG03 starts `[0, 2, 2, 2, …]`); current code yields the shifted `[0, 0, 2, 2, …]` and fails | Verified misalignment on both shipped H-containing ZMs; see §5.2 for xfail mechanics |
| ZM-5 | `zm_angles_to_radians` (361) | P0 | Columns 1,2 converted, column 0 untouched; input not mutated (uses `np.copy`) | Exact |
| ZM-6 | `zm_to_cart` (381) | P0 | Reconstructed bond lengths equal ZM column 0; bond angles equal ZM column 1; torsion angles equal ZM column 2 (recomputed from output); first three atoms equal D2 rows; golden baseline for all shipped ZMs | Independent geometry recomputation + baseline |
| ZM-7 | `get_initial_D2_for_torch` (431) | P0 | Shape `(n_atoms, 3)`; non-refinable rows equal `get_D2`; refinable rows divided by `cos φ`/`sin φ` so that `D2 × (cos/sin)` reconstruction matches `modify_D2` | Cross-check against `zm_to_cart.modify_D2` |
| ZM-8 | `to_json`/`from_json` (117/102) | P0 | Round-trip preserves all ndarrays (values + dtype class), ints, floats, strings, lists; `np.int32` cast to `int`; JSON string and dict modes both work | Round-trip equality |
| ZM-9 | `read_Gaussian_zm` (220) | P2 | Elements/connections/coords parsed; `Variables:` substitution; short lines zero-padded to 7 fields; refinable flags all zero | Synthetic Gaussian ZM fixture |
| ZM-10 | `__init__` error path (35) | P1 | ZM whose refinable torsion is defined via an H atom → `IndexError` caught, `H_atom_torsion_defs = True`, informative print, object still constructed | Synthetic ZM fixture |
| ZM-11 | `__repr__` (89) | P3 | Contains filename, non-H count, refinable torsion count, DoF string | Smoke |

### 7.2 `gallop/structure.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| ST-1 | `__init__` (73) | P0 | All documented defaults and attribute initialisation (`zmatrices == []`, `radiation.lower()`, restraint lists, `total_dof_calculated is False`, …) | Direct |
| ST-2 | `to_json`/`from_json` (150/181) | P0 | Full round-trip of a populated `Structure`: arrays, lists, `zmatrices`, `lattice` (via `as_dict`/`from_dict`), `sg_number`→`space_group` re-derivation; `space_group` itself is not serialised (assert current behaviour) | Round-trip + explicit characterisation of the `space_group` omission |
| ST-3 | `add_zmatrix` (213) | P1 | Appends a `Z_matrix`; `verbose=False` silent | Shipped ZM |
| ST-4 | `get_resolution` (225) | P0 | Bragg's law values for known 2θ/λ; rounding to `decimal_places`; vectorised input returns array | Analytic |
| ST-5 | `add_data` dispatch (240) | P0 | DASH path populates all expected keys, sets `dspacing`, `data_resolution`, `source`, `centrosymmetric`, `affine_matrices`; GSAS path sets `source="gsas"`, `data_resolution = dspacing[-1]`; unsupported source prints the menu and leaves attributes unset (characterise); case-insensitive matching (`"GSAS-II"` → gsas) | Shipped DASH + synthetic gsas |
| ST-6 | `add_data` → shelx/topas paths (240) | P2 | Correct dispatch and attribute population; note that `data_resolution` is **not** set for topas/shelx (characterise) | Synthetic fixtures |
| ST-7 | `check_centre_of_symmetry` (295) | P0 | True for the 11 Laue point groups, False otherwise, over a parametrised list of SG numbers (1, 2, 3, 14, 19, 62, 88, 148, 167, 194, 225) | pymatgen `SpaceGroup.point_group` |
| ST-8 | `get_affine_matrices` (306) | P0 | Shape `(n_ops, 4, 4)`; entries match `space_group.symmetry_ops[i].affine_matrix`; applying them to an atom yields positions inside the unit cell (mod 1) | pymatgen |
| ST-9 | `get_expanded` (325) | P0 | `just_asymmetric=False` → atom count = n_asym × n_ops; species/occus repeated per operation; ordering matches affine-matrix order; `just_asymmetric=True` returns inputs unchanged; `from_cif=True` → `n_H_connected_expanded is None` | pymatgen symmetry ops |
| ST-10 | `get_coords_occus_elements` (369) | P0 | ZM path with `ignore_H_atoms` True/False selects `_no_H` variants; stacks multiple ZMs in order; Cartesian→fractional conversion via `lattice.inv_matrix`; CIF path returns `just_asymmetric=True`, occupancy 1.0, `n_H_connected=None` | Shipped ZMs + CIF fixture |
| ST-11 | `get_coeffs_dwfactors_occus` (415) | P0 | Correct JSON file chosen for X-ray vs neutron; `ValueError` for unknown element; occupancy taken from the dummy structure; DW factors default 0 and stored in the right attribute (`dwfactors`, `dwfactors_asymmetric`, `cif_dwfactors`); `absorb_H_Z_increase` adds `n_H_connected` to Z | Direct + monkeypatched JSON |
| ST-12 | `generate_intensity_calculation_prefix` (485) | P0 | Shape `(n_reflections, n_atoms)`; `s² = (g_hkl/2)²`; X-ray `f = Z − 41.78214·s²·Σ A_i exp(−B_i s²)` recomputed independently; `f(s→0) → Z`; DW factor `exp(−B s²)` applied; electron path = `0.023934·(Z − f_X)/s²`; neutron path constant in s (tiled); occupancy scaling; `absorb_H_occu_increase` factor `(1+n_H)/(Z)`; `self.fs`/`self.prefix` populated | Independent NumPy reimplementation from the shipped JSON + physical limits |
| ST-13 | `generate_intensity_calculation_prefix` empty-ZM guard (485) | P1 | With no Z-matrices and `from_cif=False`: prints "No Z-matrices have been added!" and returns `None` | Characterisation |
| ST-14 | `get_total_degrees_of_freedom` (577) | P0 | Sums per-ZM DoF (total/external/internal/position/rotation); `zm_torsions` = stacked initial torsion angles only for ZMs with internal DoF, using `_no_H` when `ignore_H_atoms`; empty array when no flexible ZMs; `total_dof_calculated = True`; verbose printing off by default in tests | Direct |
| ST-15 | `add_restraint` (625) | P0 | **Atom-name path (works)**: global indices across multiple ZMs, `_no_H` mapping when `ignore_H_atoms`, value/weight appended, correct list selected per type, 0/1-indexing respected | Hand-built 2-ZM structure with unique labels |
| ST-16 | `add_restraint` ZM-indexed paths (625) | P0 | **Pin as broken: `@pytest.mark.xfail(reason="D2", strict=True)` + `xfail_bug`** — integer `zm` values never reach `zms`; the string path hits `self.zmatrices[i][...]` (`Z_matrix` is not subscriptable); the `zip([zms, atoms])` loop passes the two lists instead of their elements. Tests assert the documented intent so the fix has a target | Verified by reading; assert current exceptions in characterisation tests too |

### 7.3 `gallop/intensities.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| INT-1 | `get_symmetry_equivalent_points` (15) | P0 | Output shape `(n_samples, n_asym·n_ops, 3)`; P1 → identity; P-1 → `x` and `−x`; matches pymatgen op application for SG 19 and 62; batch of identical samples gives identical rows | pymatgen symmetry ops |
| INT-2 | `intensities_from_full_cell_contents` (41) | P0 | P1: `|Σ f_j exp(2πi h·r_j)|²` recomputed in NumPy for random data; centrosymmetric → `A²` only; non-centrosymmetric → `A²+B²`; dtype/shape | NumPy reimplementation |
| INT-3 | `calculate_intensities` (67) — **highest value** | P0 | Parametrised over the **20 directly verifiable** hard-coded SG numbers: hard-coded branch equals the fallback expansion on non-systematically-absent reflections, `rtol≈1e-4`. Build one `Structure` per SG from `SpaceGroup.from_int_number(n)`, call `generate_intensity_calculation_prefix(just_asymmetric=False)` and `(just_asymmetric=True)` for the two prefixes, and pass `nsamples_ones`/`affine_matrices` from that same object. Derive the allowed-reflection mask from the fallback over ≥3 random coordinate sets — do not hand-write parity rules. Include SGs 1 and 2 (special paths) and fallback-only SGs (167, 194, 225) | Measured status in §4.2.1. Prefixes are not free parameters: they are two outputs of one `Structure`, and `affine_matrices` must be the same pymatgen ops the fallback uses |
| INT-3a | SG 5 systematic absences (67) | P0 | On allowed h+k even reflections the branch equals the fallback; on forbidden h+k odd reflections it returns **non-zero** where the fallback gives zero. Pin the current non-zero values via `@pytest.mark.xfail(strict=True)` + `xfail_bug` (D20) | Empirically probed (§4.2.1). Pawley data never contains absent reflections, so impact is low — but it must not be mistaken for a formula error |
| INT-3b | SG 88 (I4₁/a) disagreement (67) | P0 | Pin the current disagreement with the fallback *on allowed reflections* (rel. dev ≈ 1) as a characterisation test that records the raw max absolute deviation. Do not assert equality | D21 — needs author adjudication on setting/origin convention |
| INT-3c | SG 148 (R-3) setting (67) | P0 | Pin the current disagreement. The branch is documented as rhombohedral-coordinate R-3 (`intensities.py:438-471`) whereas the fallback and `Structure.get_affine_matrices` use pymatgen's hexagonal-setting ops. Also pin that the commented-out hexagonal form (`intensities.py:455-470`) does **not** reproduce the fallback either | D22 — the commented form is not a verified drop-in fix |
| INT-4 | `calculate_intensities` invariants (67) | P0 | Translating all atoms by an integer lattice vector leaves intensities unchanged; scaling all occupancies by `k` scales intensities by `k²`; permuting atoms does not change the result; `n_samples=1` equals a row of a larger batch | Physical invariants |
| INT-5 | `calculate_intensities` fallback dispatch (67) | P0 | Unknown `space_group_number` uses `affine_matrices` + full-cell prefix (assert by monkeypatching/counting calls or by equivalence with INT-2 on a full cell) | Monkeypatch or direct equivalence |
| INT-6 | `apply_MD_PO_correction` (483) | P0 | `factor=1` → exact no-op (within `eps`); shape preserved; result monotonically related to `cosP`/`sinP`; `eps` guards `factor=0` | Analytic |
| INT-7 | `calculate_intensities` numerical edges | P1 | Zero scattering prefix → zero intensities; very small/large `s²`; `n_samples=0` behaviour (characterise if it errors) | Direct |

### 7.4 `gallop/zm_to_cart.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| ZC-1 | `modify_D2` (13) | P0 | Refinable indices scaled by `cos φ`/`sin φ`, others untouched; equals NumPy `get_initial_D2_for_torch` reconstruction; batch-consistent | Cross-check with `z_matrix` |
| ZC-2 | `zm_to_cart` (37) | P0 | Torch output ≈ NumPy `Z_matrix.zm_to_cart` at initial torsions; changing one torsion only affects atoms at/after its connection; identical samples in a batch agree; shapes `(n_samples, n_atoms, 3)` | Two independent implementations |
| ZC-3 | `get_rotation_matrices` (85) | P0 | `RᵀR = I`, `det = +1` for random unit quaternions; `(1,0,0,0)` → identity; `scipy.spatial.transform.Rotation.from_quat` cross-check (watch quaternion ordering conventions); `R` is the transpose of the matrix produced by the generated code path (see D3) | scipy + invariants |
| ZC-4 | `rotate_and_translate` (123) | P0 | Rotation applied in Cartesian space, then `lattice.inv_matrix` conversion, then translation; identity rotation + zero translation → fractional coords of input; batch | Analytic |
| ZC-5 | `get_asymmetric_coords` (150) | P0 | Mixed structure (single atom + rigid body + flexible ZM) → correct atom ordering and total atom count; position/rotation/torsion index blocks are honoured; quaternions normalised internally; rigid bodies use `init_cart_coords`; single atoms are pure translations | Direct with hand-built index tensors |
| ZC-6 | `get_asymmetric_coords` DoF edge cases | P1 | `zm_dof == 7` uses the rigid path; `zm_dof > 7` uses the NeRF path; `zm_dof == 3` uses translation only; `zm_dof` between 3 and 7 (invalid) — characterise | Direct |
| ZC-7 | `get_asymmetric_coords_from_numpy` (231) | P1 | Returns NumPy; default `n_samples=1`; shapes match the Structure's asymmetric unit; round-trip against `get_asymmetric_coords` | Direct |
| ZC-8 | `zm_to_cart_writer` (live definition at 400) | P2 | Generated source parses; executing it reproduces `zm_to_cart` output for a fixed ZM; `usejit=True/False` both work; file written to `tmp_path` | Exec + compare |
| ZC-9 | `unrolled_module_writer` (live definition at 441) | P2 | Same as ZC-8 for the full `get_fractional_coords` module; existing file is deleted and rewritten; returned line list matches file content | Exec + compare |
| ZC-10 | duplicate definitions (270/311 vs 400/441) | P3 | `xfail_bug` + strict `xfail` characterisation note: assert that the module attribute is the *later* definition (by source inspection or behaviour) so a refactor cannot silently edit dead code | See D3 |

### 7.5 `gallop/tensor_prep.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| TP-1 | `get_zm_related_tensors` (12) | P0 | Index blocks for 1, 2 and 3 ZMs: position blocks contiguous, rotation blocks offset by total positions, torsion blocks contiguous from 0; `zmatrices_degrees_of_freedom` values; `initial_D2` repeated `n_samples` times; `torsion_refinable_indices` dtype `int64`; `bond/angle/torsion_connection` dtype `int64`; `init_cart_coords` populated only for `dof == 7` (else `[]`); `nsamples_ones` shape `(n_samples, n_atoms_asym, 1)`; `Structure.position_indices/rotation_indices/torsion_indices` set; `_no_H` variants when `ignore_H_atoms` | Hand-built multi-ZM structure + shipped ZMs |
| TP-2 | `get_dw_factors` (222) | P1 | Merged dict from all ZMs; later ZMs overwrite on element collision (characterise) | Direct |
| TP-3 | `get_data_related_tensors` (237) | P0 | `n_reflections=None` → all; `> len(hkl)` → clamped; `<= 0` → `AssertionError`; `hkl` transposed to `(3, n)`; inverse covariance sliced `[:n,:n]`; `observed_intensities[:n]`; `chisqd_scale_sum_1_1 == A @ I_obs`; `affine_matrices`/`lattice_inv_matrix` converted with the requested dtype/device; verbose printing on/off | Direct + toy data |
| TP-4 | `get_all_required_tensors` (294) | P0 | `AssertionError` with no ZMs and `from_CIF=False`; auto `get_total_degrees_of_freedom` when `total_external_degrees_of_freedom is None`; random external in `[0,1)` for positions and `[−1,1]` for rotations; random internal in `[−π,π]`; `requires_grad` respected; supplied NumPy arrays converted with `n_samples` taken from `external.shape[0]`; mismatched external/internal lengths raise; returned keys exactly `{"zm", "int_tensors", "chisqd_tensors"}`; prefix tensors sliced to `n_reflections` | Direct |
| TP-5 | `get_all_required_tensors` `from_CIF=True` (294) | P1 | `asymmetric_frac_coords` reshaped `(1, n_atoms, 3)`, `nsamples_ones` present, `lattice_inv_matrix` removed, `"zm"` absent from the returned dict; DW factors read from the CIF attribute — **characterise D7** (attribute-name mismatch) | CIF fixture |
| TP-6 | `get_PO_tensors` (439) | P1 | `cosP`/`sinP` shapes; `sinP = sqrt(1−cosP²)` with negatives clipped; PO axis `(0,0,1)` gives known `cosP` for `00l` reflections; `factor` shape `(n_samples,1)` and `requires_grad`; `n_reflections` clamping/assertion as TP-3 | Analytic + toy data |
| TP-7 | `get_restraint_tensors` (488) | P0 | Keys and dtypes for all 15 entries; `restrain_d/a/t` flags True only when restraints exist; angles→`cos`, torsions→`sin`+`cos` in degrees→radians; `_no_H` lists selected when `ignore_H_atoms`; empty restraint lists → empty tensors with flags False; `lattice_matrix` matches `Structure.lattice.matrix` | Hand-built restraints |
| TP-8 | `get_profile_tensors` (571) | P1 | Subset by `n_contributing_peaks > 0`; stride by `step`; `weights = 1/esd²`; `scale_numerator = Σ I_obs` over the subset; shapes | Toy profile data |

### 7.6 `gallop/chi2.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| CH-1 | `calc_int_chisqd` (17) | P0 | Closed-form check on a 3-peak toy problem (hand-computed `A`, `I_obs`, `scale`, `χ²`); perfect proportionality (`I_calc ∝ I_obs`) → ≈0; invariance of χ² to global scaling of `I_calc`; batch dimension; denominator `n_peaks − 2` | NumPy reimplementation of the same formula + hand computation |
| CH-2 | `calc_int_chisqd` edge cases | P1 | `n_peaks <= 2` → division-by-zero/negative denominator behaviour (characterise, D10); single sample; `inverse_covariance_matrix` non-diagonal case | Direct |
| CH-3 | `calc_prof_chisqd` (64) | P0 | Closed-form check on a small profile (`n_points=5`, 2 peaks); scaling factor `ΣI_obs / ΣI_calc_profile`; `weights = 1/esd²`; denominator `n_points − 2`; monotonicity when the profile is perturbed | NumPy reimplementation |
| CH-4 | `get_chi_2` (97) | P0 | Equals the manual pipeline `get_asymmetric_coords → calculate_intensities → calc_int_chisqd`; `profile=` argument switches to `calc_prof_chisqd`; passes `**tensors` correctly | Direct comparison |
| CH-5 | `get_chi2_from_CIF` (177) | P1 | Returns a NumPy array; equals the manual CIF pipeline; `n_reflections` respected; `include_dw_factors=False` path; `device`/`dtype` honoured | CIF fixture + direct comparison |

### 7.7 `gallop/optim/restraints.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| RS-1 | `get_restraint_penalties` — distances (11) | P0 | For two atoms at a known Cartesian separation: penalty `= w·(d_expected − d_actual)²`; zero when exact; summed over multiple restraints; batch | Analytic geometry |
| RS-2 | `get_restraint_penalties` — angles (11) | P0 | Penalty `= w·(cos θ_expected − cos θ_actual)²` using the two bond vectors defined by `a_atoms[:,0..1]` and `[:,2..3]`; zero when exact | Analytic geometry |
| RS-3 | `get_restraint_penalties` — torsions (11) | P0 | Penalty `= w·((sin φ_expected − sin φ_actual)² + (cos φ_expected − cos φ_actual)²)`; zero when exact; sign/periodicity | Analytic geometry |
| RS-4 | `get_restraint_penalties` — flags and shapes (11) | P0 | All flags False → zeros with shape `(n_samples,)`; each flag independently enables only its term; empty atom tensors with a True flag (characterise); fractional→Cartesian conversion via `lattice_matrix` | Direct |
| RS-5 | `get_restraint_penalties` — scale invariance | P1 | Penalties are invariant to a uniform lattice scaling only for distance terms (angles/torsions invariant); document | Analytic |

### 7.8 `gallop/optim/local.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| OL-1 | `get_minimiser_settings` (24) | P0 | Exact default dict (keys and values) for a structure with known `len(hkl)`; `n_reflections == len(hkl)`; no shared mutable defaults | Direct |
| OL-2 | `adjust_lr_1_over_sqrt` (67) | P0 | `lr = lr0/√(i+1)`; writes to every `param_group['lr']`; returns the same value | Closed form |
| OL-3 | `adjust_lr_1_cycle` (86) | P0 | Piecewise closed-form checks in all three phases (warm-up `i < final//2`, cool-down `i ≤ final`, tail `i > final`); `betas` and `momentum` written; second param group gets `lr/10`; exact boundary values at `i = final//2` and `i = final`; `final < 2` edge (characterise `ZeroDivisionError`, D8-adjacent) | Independent piecewise reimplementation |
| OL-4 | `update_learning_rate` (276) | P0 | Each schedule (`1cycle`, `sqrt`, `constant`, `array`) returns the expected value and mutates the optimiser; `array` indexing is exact; unknown schedule falls back to `1cycle` with the documented print; `array` with too-short input (characterise, D8) | Closed form + characterisation |
| OL-5 | `get_loss` (139) | P0 | `sse` = `Σ(χ²+P)²`; `sum` = `Σ(χ²+P)`; `xlogx` = `Σ(χ²·log χ² + P)`; `restraint_weight_type="constant"` vs `"min_chi2"` vs `"chi2"`; `chi2_no_grad` is detached (no grad flow); `loss=None` → sum; callable loss with 1 and 2 arguments; unknown loss prints and returns `None` (characterise); case-sensitivity of the `"constant"` comparison (characterise) | Independent computation on a small tensor |
| OL-6 | `find_learning_rate` (195) | P1 | With a toy structure and `n_trials≈20`, returns 4-tuple `(trial_values, losses, multiplication_factor, lr)`; `losses` length matches; returned `lr = mult × argmin(trial_values)`; `plot=False`; `minimiser_settings=None` → prints error and returns `None`; `multiplication_factor=None` heuristic branches (drive with monkeypatched losses) | Direct + monkeypatch |
| OL-7 | `minimise` — result contract (309) | P0 | Keys `external`, `internal`, `chi_2`, `GALLOP Iter`; `chi_2` shape `(n_samples,)`; `external`/`internal` shapes match `Structure` DoF; `best_chi_2_with_H` present; `prof_chi_2`/`calc_profile` present for DASH source; `n_iterations` respected; final DoF/χ² are consistent (no post-step mismatch) | Toy structure, CPU, `n_iterations≈10` |
| OL-8 | `minimise` — optimisation actually works | P0 | Starting from random DoF with a fixed seed, `min(chi_2)` after ~25–50 iterations is strictly lower than the initial `min(chi_2)`; on Famotidine + FOGVIG03 a loose threshold is met | Integration smoke; keep `n_samples` small (32–256) and `n_reflections` small |
| OL-9 | `minimise` — side effects | P0 | `Structure.ignore_H_atoms` is restored after the run; `save_CIF=False` writes nothing; `save_CIF=True` writes one CIF into `tmp_path`; tensors are deleted (no lingering CUDA allocations — CPU smoke) | Direct + tmp_path |
| OL-10 | `minimise` — optional features | P1 | `include_PO=True` adds `MD_factor`/`PO_axis` and refines the factor; `profile=True` uses profile chi²; `use_restraints=True` adds the penalty; `save_trajectories`/`save_loss`/`save_grad` add the expected keys with correct shapes | Toy structure, tiny runs |
| OL-11 | `minimise` — torsion shadowing (309) | P1 | `torsion_shadowing=True` with `internal=None` → `RuntimeError`; with `Z_prime>1` the result `internal` is expanded back to the full width; permutation signs flip for non-centrosymmetric/mapping cases | Hand-built structure |
| OL-12 | `minimise` — optimiser selection (309) | P1 | `"Adam"`, `"Yogi"`, `"DiffGrad"` (case-insensitive) construct and run; unknown string → `SystemExit`; a duck-typed custom optimiser with `param_groups` is accepted; an object without `param_groups` → `SystemExit` | Monkeypatch/inspect `optimizer.param_groups` |
| OL-13 | `minimise` — LR schedules (309) | P1 | All four schedules run; `learning_rate` as array vs float; `learning_rate_schedule="array"` with `learning_rate[0]` initialisation | Smoke + OL-4 |
| OL-14 | `minimise` — H-inclusive χ² (309) | P1 | With `ignore_H_atoms=True`, `best_chi_2_with_H` is computed with H included and differs from `chi_2.min()`; with `ignore_H_atoms=False`, it equals `chi_2.min()` | Direct |
| OL-15 | `minimise` — profile χ² block (309) | P1 | `Structure.source == "dash single crystal"` skips the profile block (characterise, D11); `prof_chi_2` matches a direct recomputation from `calc_profile` and `Structure.profile` | Direct |
| OL-16 | `minimise` — exception safety | P2 | `@pytest.mark.xfail(reason="D6", strict=True)` + `xfail_bug`: `Structure.ignore_H_atoms` is set `False` only *after* the optimisation loop (`local.py:735-752`), so an exception inside the loop leaves the flag untouched at its original value — a test that raises there proves nothing. Monkeypatch `local.intensities.calculate_intensities` with a counter that raises **on the final call**, i.e. after `local.py:741`, then assert the flag is restored to its initial value | See D6; the counter is essential, otherwise the test passes vacuously |

### 7.9 `gallop/optim/swarm.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| SW-1 | `Swarm.__init__` (19) | P0 | Defaults (`n_particles`, `n_swarms`, `inertia`, `c1`, `c2`, `inertia_bounds`, `use_matrix`, `limit_velocity`, `vmax`, `global_update_freq`); `best_subswarm_chi2 == []` when None | Direct |
| SW-2 | `get_initial_positions` — latin (97) | P0 | Shapes `(n_particles, total_external)` / `(n_particles, total_internal)`; rotations in `[−1,1]`; torsions in `[−π,π]`; positions in `[0,1)`; per-subswarm Latin hypercube blocks; deterministic under a fixed seed | Statistical bounds + seed |
| SW-3 | `get_initial_positions` — uniform (97) | P0 | Same shapes; **characterise D4**: torsions are sampled in `[−1,1]` rather than `[−π,π]` | Characterisation |
| SW-4 | `get_initial_positions` — bookkeeping (97) | P0 | `n_particles` not divisible by `n_swarms` → adjusted downward with prints and divisible result; invalid `method` → `AssertionError`; `get_total_degrees_of_freedom` called when needed | Direct |
| SW-5 | `get_initial_positions` — MDB (97) | P1 | Synthetic `.dbf` → `distributions` cached; torsion resampling preserves shape; mismatched MDB count prints "Not enough"/"Too many" and leaves `init_internal` unchanged | Synthetic `.dbf` |
| SW-6 | `update_best` (199) | P0 | Best position/χ² updated only where χ² improves; unchanged elsewhere | Hand-built arrays |
| SW-7 | `get_position_from_dof` (210) | P0 | Translation → `sin/cos(2π·(x mod 1))`; quaternions normalised; torsions → `sin/cos`; output width `2·n_pos + n_rot + 2·n_tor`; all values in `[−1,1]` | Direct |
| SW-8 | `get_new_external_internal` (258) | P0 | Round-trip with `get_position_from_dof` recovers translations modulo 1 (range `[−0.5,0.5)`), unit quaternions and torsions modulo 2π; shapes match the original DoF widths | Round-trip with documented ambiguity |
| SW-9 | `PSO_velocity_update` (302) | P0 | With seeded RNG and hand-computed single-particle case: `v' = ω·v + c1·R1·(g − x) + c2·R2·(p − x)`; inertia variants (`"random"`, `"ranked"`, `"r_ranked"`, float, unknown → 0.5 with print); `use_matrix=False` broadcasts per-particle scalars; `global_best_pos` selects the single best row | NumPy reimplementation |
| SW-10 | `get_new_velocities` (372) | P0 | Per-subswarm path updates each block independently and replaces `best_subswarm_chi2`; global path updates all at once and **appends** to `best_subswarm_chi2` (characterise D9); `swarm_progress` accumulates; velocity clipping to `±vmax` when `limit_velocity=True`, untouched otherwise; `"ranked_all"` inertia | Direct + characterisation |
| SW-11 | `update_position` (450) | P0 | First call initialises `particle_best_position` and zero `velocity`; accepts either `result` dict or explicit arrays; missing DoF → `SystemExit`; `n_swarms` override; `global_update_freq` triggers a global update on `(run+1) % freq == 0 and run != 0`; returned external/internal shapes | Direct |
| SW-12 | `get_CIF_of_best` (525) | P1 | `one_for_each_subswarm=True` → one CIF per subswarm, named with `_swarm_<i>`; `False` → single best CIF; `chi2s` correspond to per-subswarm minima; `run=None` uses `len(swarm_progress)`; files land in `tmp_path` | tmp_path + file names |
| SW-13 | `reset_position_and_velocity` (593) | P1 | Clears best position/velocity/progress/subswarm chi² | Direct |

### 7.10 `gallop/optim/__init__.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| OS-1 | `seed_everything` (20) | P0 | Repeated calls with the same seed reproduce `random`, `np.random` and `torch.rand` draws; `change_backend=True` sets cuDNN flags; `PYTHONHASHSEED` env var set; safe on CPU-only machines | Direct |
| OS-2 | `optim` package exports (n/a) | P2 | `optim.Swarm`, `optim.local`, `optim.swarm` are importable and are the same objects referenced elsewhere | Smoke |

### 7.11 `gallop/files/dash.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| FD-1 | `read_DASH_sdi` (188) | P0 | Shipped Famotidine: filenames resolved, unit cell (6 values), `sg == 14`, `sg_setting == "b1"`, `PawleyChiSq == 5.24`; `Single ...` line → `"Single Crystal"`; cwd-dependence characterised (D12); `.strip(".\\")` filename-mangling characterised (D13) | Shipped + synthetic |
| FD-2 | `read_DASH_dsl` (152) | P0 | λ = 1.54056 for Famotidine; returns `None` when no `rad` line (characterise) | Shipped + synthetic |
| FD-3 | `read_DASH_tic` (168) | P0 | Length equals the `.hcv` peak count; float dtype; monotonic increase; first/last values | Shipped |
| FD-4 | `read_DASH_hcv` (102) | P0 | hkl/I/σ shapes; hkl integers; `I` and `σ` positive; matrix symmetric; diagonal equals `σ²`; length equals peak count | Shipped + hand-built |
| FD-5 | `get_DASH_inverse_covariance_matrix` (61) | P0 | Hand-built 3-peak case: exact expected matrix; cutoff behaviour at 0/20/100 %; off-diagonal mirrored (`matrix[j][i] += matrix[i][j]`); last row diagonal only; threshold is inclusive (`>=`) | Exact hand computation |
| FD-6 | `read_DASH_pik` (231) | P0 | `profile` shape `(n_points, 3)`; `n_contributing_peaks` int and matches column 4; `baseline_peaks` shape `(n_peaks, n_points)`; row sums equal the per-peak profile values; peak rows placed at the correct 2θ offsets; zero-peak lines produce no baseline row | Shipped + synthetic edge case |
| FD-7 | `get_data_from_DASH_sdi` (14) | P0 | End-to-end dict: all 14 keys present with expected shapes/dtypes; lattice parameters match the `.sdi`; `space_group.int_number == 14`; `original_sg_number == sg_number` | Shipped |
| FD-8 | `get_data_from_DASH_sdi` — `dspacing`/resolution (14) | P1 | `Structure.add_data` computes `dspacing` and `data_resolution` from `twotheta`; `data_resolution` equals `get_resolution(twotheta[-1])` | Shipped + ST-4 |

### 7.12 `gallop/files/gsas.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| FG-1 | `IndexGPX` (76) | P2 | Reads a synthetic pickled GPX tree into `{name: {'data': ...}}` plus the name list; missing trailing pickle entries handled via `EOFError` | Synthetic `.gpx` |
| FG-2 | `get_GSAS_inv_cov_matrix` (118) | P2 | With hand-built `cov_subset`/`names_all`/`names_subset`: peak-only rows selected (`PWLref`), inverse correlation computed, missing peaks filled by repeating the previous σ and dividing intensities by `k+1`, correlation rows prefixed with `1.` values, cutoff comparison uses `|corr| >= cutoff/100`, final matrix symmetric and equals `diag(σ)·corr·diag(σ)` | Exact hand computation on a small matrix |
| FG-3 | `get_data_from_GSAS_gpx` (12) | P2 | Synthetic GPX: `wavelength` from `Lam`/`Lam1`, hkl/dspacing/I/σ parsed from `Pawley ref`, lattice from `Cell`, `space_group`/`sg_number`/`original_sg_number` set; `Structure.add_data(source="GSAS-II")` integration | Synthetic `.gpx` |
| FG-4 | `get_GSAS_inv_cov_matrix` — positivity | P3 | Result is positive-definite for the synthetic case; document behaviour for real-world non-PD matrices | NumPy eigenvalues |

### 7.13 `gallop/files/topas.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| FT-1 | `get_TOPAS_matrix` (11) | P2 | Rows parsed for `iprm` lines; the `-`-splitting logic handles `12.3-4.5` (two values), `-12.3` (one) and `1-2-3` (two negatives); non-`iprm` lines contribute empty rows | Hand-built line lists |
| FT-2 | `get_data_from_TOPAS_output` (41) | P2 | Synthetic output: cell parameters, `space_group`, `gof` product, peak rows (`len(line)==8` and `@`), multiplicity correction (`I/m`, covariance scaled by `1/m` both sides), `inverse_covariance_matrix == inv(C_matrix_mult_corrected)`, lattice/space-group construction | Synthetic file |
| FT-3 | `get_data_from_TOPAS_output` — types | P2 | **Characterise D5**: `dspacing` and `twotheta` are NumPy string arrays, not floats; document impact on `tensor_prep.get_data_related_tensors(verbose=True)` | Synthetic file |
| FT-4 | `get_data_from_TOPAS_output` — cutoff | P3 | `percentage_cutoff_inv_cov` is stored but not applied (comment in source); assert it does not change the matrix | Synthetic file |

### 7.14 `gallop/files/shelx.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| FS-1 | `get_data_from_ins` (68) | P2 | `TITL` → space group symbol; `CELL` → 6 values; wavelength taken from `line[1]` (i.e. `a`) — characterise this quirk | Synthetic `.ins` |
| FS-2 | `get_data_from_cif` (82) | P2 | Cell lengths/angles with ESDs stripped; `_space_group_IT_number` and `_symmetry_Int_Tables_number` spellings; wavelength keys; returns `(sg_number, cell, wavelength)` | Synthetic CIF |
| FS-3 | `get_data_from_hkl` (110) | P2 | HKLF-4 parsing; `0 0 0` and `99 99 99` sentinel rows skipped; lines with ≤3 fields ignored; int/float dtypes | Synthetic `.hkl` |
| FS-4 | `get_shelx_data` (14) | P2 | Dispatch on `.cif` vs `.ins`; `.hkl` derived from the base filename when `hklfile=None`; unknown extension → `ValueError`; descending d-spacing sort applied consistently to hkl/I/dspacing; `inverse_covariance_matrix = diag(1/σ²)` | Synthetic pair |

### 7.15 `gallop/files/__init__.py` (CIF I/O)

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| FC-1 | `get_CIF_atomic_coords_and_species` (29) | P1 | Species and fractional coordinates read; ESD parentheses stripped (`0.1234(5)` → `0.1234`); `cif_frac_coords` shape `(n_atoms, 3)`; `ignore_H_atoms=True` populates `_no_H` variants; default DW factors 3.0 (non-H) / 6.0 (H) only when `add_CIF_dw_factors=True`; attribute name is `CIF_dw_factors` (characterise D7) | CIF fixture |
| FC-2 | `DASHCifWriter` (76) | P1 | Written CIF re-parsed by pymatgen `CifParser`: cell, space-group number, `Z`, atom site count, occupancies, labels; `symprec=None` → single `x, y, z` operator; `symprec` set → operator count equals the space group's; `wavelength`/`temperature`/`PO`/`Z_prime` fields; `significant_figures` precision; `write_file` writes to `tmp_path` | pymatgen round-trip |
| FC-3 | `save_CIF_of_best_result` (245) | P0 | Filename format with and without `start_time` (run number = `GALLOP Iter + 1`, χ² rounded to 3 dp, reflection count); `n_reflections` clamped to `len(hkl)`; `ignore_H_atoms` temporarily set False and **restored** afterwards; species/occupancies include H; site labels only when globally unique; `PO_axis`/`MD_factor` → `_pd_proc_ls_pref_orient_corr`; profile comment for DASH; `original_sg_number` preferred over `sg_number`; file written into `tmp_path` | Direct + pymatgen parse |
| FC-4 | `get_multiple_CIFs_from_trajectory` (359) | P2 | Picks the best particle from the last trajectory entry; writes then deletes a `plot*.cif`; returns one CIF string per frame; H rows retained only when `ignore_H_atoms=False` | Synthetic trajectory dict |
| FC-5 | `save_animation_from_trajectory` (415) | P3 | `just_full_cell`, `just_asymmetric_unit` and combined modes write an HTML file with the expected suffix (`_cell_anim`, `_asym_anim`, `_both_anim`) and non-empty JS; `return_view=True` returns a py3Dmol view | tmp_path smoke |

### 7.16 `gallop/multiGPU.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| MG-1 | `minimise` — GPU splitting (57) | P2 | `GPU_split` percentages → correct `start`/`end` slices (`ceil` semantics), GPU ids mapped to `cuda:<id>`, per-device `use_progress_bar`/`verbose` flags; total particles covered; `pool=None` creates and closes a pool while a supplied pool is left open | **Monkeypatch `multiGPU`** to return fake per-GPU dicts — no CUDA needed |
| MG-2 | `minimise` — result merging (57) | P2 | `external`/`internal` stacked in device order; `chi_2`/`best_chi_2_with_H` concatenated; `PO_axis`/`MD_factor` merged; profile results selected from the device with the lowest `prof_chi_2`; `best_chi_2_with_H` reduced with `min`; `GALLOP Iter` set; final CIF call uses the correct `n_reflections` | Same monkeypatch |
| MG-3 | `minimise` — structure pickling (57) | P2 | `struct.to_json(return_json=False)` output is accepted by `Structure.from_json(is_json=False)` (ties back to ST-2) | Direct |
| MG-4 | `multiGPU` (18) | P3 | `@pytest.mark.gpu` only: real run on 1 GPU with tiny particle count; `device` set to `cuda:<GPU>`; `torch.cuda.empty_cache()` called; result keyed by GPU id | Requires CUDA |

### 7.17 `gallop/cli.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| CL-1 | `main` (6) | P3 | Monkeypatch `subprocess.run`: command is `[sys.executable, "-m", "streamlit", "run", <packaged path>]`; `FileNotFoundError` from `subprocess.run` prints the streamlit-not-found message and exits 1 | Monkeypatch only; no real Streamlit. The `files('gallop').joinpath(...)` guard (`cli.py:8-13`) only raises when the *package* is missing, so the plan's original "missing script" assertion is not realistically triggerable — treat as unverifiable from source rather than a test |

### 7.18 Explicitly excluded

| Module | Reason |
|---|---|
| ~~`gallop/streamlit_utils/*`~~ | **Now in scope** — see §7.19–§7.24 (Phase 6, lower priority) |
| ~~`gallop/gallop_streamlit.py`~~ | **Now in scope** — see §7.24 (Phase 6) |
| `gallop/user_settings/Default.json` | Not tested as data, but its key set is pinned by the SET-4/SFL-6 schema-contract tests |
| `gallop/example_data/__init__.py` | Empty package marker |
| `Structure.__repr__` (`structure.py:147`) | Trivial one-liner returning `self.name`; deferred rather than tested |
| `DASHCifWriter.ciffile` (`files/__init__.py:226`) and `.__str__` (`files/__init__.py:232`) | Thin accessors exercised indirectly by FC-2, which parses `writer.cf`; assert via `str(writer)` inside FC-2 instead of dedicated IDs |

### 7.19 `gallop/streamlit_utils/settings.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| SET-1 | `get_options` (19) | P3 | An existing value is moved to the front of the returned list; an unknown value triggers `st.warning` and is still returned first; the input list is mutated in place (characterise) | Pure function + `st` stub |
| SET-2 | `load_settings` (26) | P3 | Returns `(all_settings, filename)`; `Default.json` is offered first regardless of glob order; the selected file's JSON is parsed and merged | AppTest |
| SET-3 | `save_settings` (55) | P3 | The settings dict round-trips through JSON; **it writes into the installed package directory** (`filedir/user_settings`) while the `os.mkdir("GALLOP_user_settings")` branch creates a CWD directory that is never written to (D27). Guard with a temporary `gallop.__file__`/filesystem shim | AppTest + tmp_path |
| SET-4 | `get_all_settings` (447) | **P3 — highest UI value** | **Schema contract**: the returned dict contains every key read via `all_settings["…"]` anywhere in `gallop/`; nothing is read that is absent from both this dict and `Default.json`; each of the three sub-functions contributes its documented keys | Pure — driven by `settings_factory`, no widgets |
| SET-5 | `pso_settings` (356) | P3 | Conditional bookkeeping: `global_update` off → `global_update_freq = n_GALLOP_iters`; `randomise_worst` off → `randomise_percentage = 0`, `randomise_freq = n_GALLOP_iters + 1`; inertia `"constant"` → scalar, otherwise named type with `inertia = 0.7` and ordered bounds; `limit_velocity` off → `vmax = 1.0` | AppTest widget driving |
| SET-6 | `local_settings` (123) | P3 | Device mapping: `"CPU"` → `torch.device("cpu")`, `"Auto"` → `None`, `"Multiple GPUs"` → `cuda:<first GPU>`, enumerated GPU → `cuda:<id>`; PO axis string parsed to ints only when valid, so **invalid input leaves the key unset** (D23); profile/step wiring | AppTest widget driving |
| SET-7 | `general_settings` (77) | P3 | `temperature` accepted; restraint-count inputs bounded by their enabling checkboxes; `n_GALLOP_runs` present | AppTest |

### 7.20 `gallop/streamlit_utils/structure.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| SST-1 | `get_name` (18) | P3 | Name derived from the `.sdi`/`.gpx`/`.out`/`.cif`/`.ins` basename per program; an explicit name wins; the placeholder/empty name falls through to derivation; SHELX with neither cif nor ins → `AssertionError` | Pure |
| SST-2 | `add_data` (37) | P3 | Correct `source=` per program with `percentage_cutoff` forwarded; SHELX prefers `cif` over `ins` when both are present | monkeypatch `Structure.add_data` |
| SST-3 | `add_zmatrices` (53) | P3 | Input is sorted before adding; an H-atom-torsion ZM emits the warning, sets `struct.ignore_H_atoms = False` and is still added; `ignore_H_atoms=False` adds directly | AppTest or `st` stub |
| SST-4 | `get_minimiser_settings` (69) | **P3 — highest UI value** | Pure mapping: `reflection_percentage` → `ceil`, clamped to `len(hkl)`; device strings (including `"0 = NVIDIA…"` → `cuda:0`, `"Multiple GPUs"` → first GPU); `include_PO` → `PO_axis` list from a comma string; `optim.lower()`; `Z_prime`; `restraint_weight_type`; `profile`/`step`; `animate_structure` → `save_trajectories`; `streamlit=True`; and restraint parsing (distance 4-field, angle 6-field, plus the 5-field angle variant that duplicates an atom — D26) | Pure via `settings_factory`; no widgets involved |
| SST-5 | `get_swarm` (162) | P3 | `n_particles = swarm_size × n_swarms` as ints; `inertia` scalar vs named type; bounds coerced to a tuple; every kwarg forwarded to `Swarm` | Pure |
| SST-6 | `find_learning_rate` (182) | P3 | Normalisation maths; auto-mult heuristic branches (1.0 / 0.75 / 0.5) and `all_settings["mult"]` update; `minimiser_settings["learning_rate"]` set on both branches; `RuntimeError` → `failed = True` with the memory-specific vs unknown message; the multi-GPU branch slices `external` by the first GPU's percentage | monkeypatch `optim.local.find_learning_rate` + AppTest |

### 7.21 `gallop/streamlit_utils/files.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| SFL-1 | `get_files` (29) | P3 | Example path returns the correct `.sdi` plus ZM paths for both examples; upload path classifies `.sdi/.gpx/.out/.json/.dbf/.hkl/.ins/.cif/.zmatrix`; the **15-element tuple is returned in the exact order the app unpacks** (a brittle coupling worth pinning); `load_settings_from_file` filtering drops unselected labels | `fake_upload` + AppTest; `app_cwd` |
| SFL-2 | upload write path (29) | P3 | Non-gpx uploads are written to the CWD under their uploaded name, gpx as bytes; `data.decode("utf-8")` raises on non-UTF-8 input (characterise); CRLF/CR content is normalised to LF while LF content is preserved verbatim (verified 2026-09-21 — the round trip is content-safe) | Direct with `fake_upload`; tmp_path |
| SFL-3 | `remove_uploaded_files` (168) | P3 | Deletes by `.name`; missing file falls back to the space→underscore name; both missing prints and continues; no-op when `clear_files=False` | tmp_path |
| SFL-4 | `get_zipname` (181) | P3 | Creates `GALLOP_results/<YYYY-Mon-DD>/`; the returned filename contains **no spaces** because the structure name is space-stripped too (D25); run number is `run+1`; time component is `HH-MM` | tmp_path |
| SFL-5 | `get_download_link` (199) | P3 | First call creates the zip and removes the settings JSON; later calls append; the animation HTML is included only when `animate_structure`; it **globs and deletes every `*_chisqd_*` file in the CWD** (assert exactly which files are removed and that non-matching files survive); returns an HTML anchor with a base64 payload | tmp_path |
| SFL-6 | `settings_labels` (17) | P3 | Every label is either a `Default.json` key or a key derived in the settings UI (`PO_axis`); the list matches the keys the load-multiselect filters on | Pure schema check, companion to SET-4 |

### 7.22 `gallop/streamlit_utils/plots.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| SPL-1 | `plot_swarms` (20) | P3 | The swarm label vector is `1…n_swarms` per block of `swarm_size`; the chart is built when `len(chi_2) == n_swarms × swarm_size`; a mismatched length is characterised; note the global `alt.data_transformers.disable_max_rows()` side effect | AppTest; assert chart element exists |
| SPL-2 | `plot_structure` (42) | P3 | Non-animation: CIF written, H lines filtered when `hide_H`, file removed, py3Dmol JS emitted; animation: `get_multiple_CIFs_from_trajectory` + `save_animation_from_trajectory` called with the configured `interval` | tmp_path + AppTest |
| SPL-3 | `plot_profile` (85) | P3 | DASH: writes χ²_int, χ²_prof and the prof/Pawley ratio rounded to 3 dp, draws both axes and uses `calc_profile`; non-DASH prints the "only supported" message; a missing `prof_chi_2` is characterised | AppTest; monkeypatch matplotlib display |

### 7.23 `gallop/streamlit_utils/__init__.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| SU-1 | `get_itertext` (243) | P3 | Base text; global-update suffix when enabled and `(i+1) % freq == 0 and i != 0`; shadow suffix at `shadow_iters`; randomise suffix at `randomise_freq`; combined ordering | **Pure, no widgets — the cheapest UI test in the plan** |
| SU-2 | `improve_GPU_memory_use` (32) | P3 | Runs a 1-particle/1-swarm initialisation plus tensors and χ² on CPU with `requires_grad=False`; returns `None`; does not mutate `minimiser_settings` | `toy_structure` |
| SU-3 | `display_info` (103) | P3 | Four expanders render; the DoF table shows `dof − 1` for ZMs with 4 rotation DoF and a correct total; the data table indexes `dspacing[n_reflections-1]`; device-name resolution for `"Auto"` vs an enumerated GPU | AppTest |
| SU-4 | `browse_solved_zips` (176) | P3 | Missing `GALLOP_results` → message; date directories sorted descending and grouped by year-month; zips newest-first; download anchors rendered; **any non-conforming entry raises `ValueError`** (D28) | tmp_path + AppTest |
| SU-5 | `sidebar` (56) | P3 | Load → settings → save round trip; the reset button writes `reset.bat`/`reset.py` and calls `os.system` (monkeypatch `os.system` and `os.name` — never execute the reset) | AppTest + monkeypatch |
| SU-6 | `instructions` (234) | — | **Unreachable today** (call site commented out at `gallop_streamlit.py:29-30`) — deliberately untested, see D29 | — |

### 7.24 `gallop/gallop_streamlit.py`

| ID | Function (line) | P | What to assert | Oracle / notes |
|---|---|---|---|---|
| APP-1 | module render (1-30) | P3 | `AppTest.from_file` executes page config, title and the sidebar radio; switching to "View previous results" renders the results browser instead of the settings panel; no exception | AppTest |
| APP-2 | Solve guard (38-41) | P3 | Clicking Solve with zero Z-matrices shows "No files uploaded…" and never constructs a `Structure` | AppTest |
| APP-3 | end-to-end example run (42-200) | P3 (`slow`) | Select "Use examples" → "Famotidine form B", set `n_swarms=1`, small `swarm_size`, `n_GALLOP_iters=1`, small `n_LO_iters`, `find_lr=False`, then Solve: no exception; `GALLOP_results/<date>/*.zip` created; the settings JSON is written then removed; `*_chisqd_*` CIFs are consumed; a download anchor is rendered | AppTest + `app_cwd`; runs one real optimisation iteration on CPU |
| APP-4 | GPU branches (128-136) | P3 | With `torch.cuda.device_count()` monkeypatched to 0 the multi-GPU path is skipped and `optim.local.minimise` is used, with no pool close/join. Real pool creation stays GPU-only (`gpu`) | monkeypatch |
| APP-5 | error handling (144-160) | P3 | `RuntimeError("out of memory")` → GPU-memory guidance and a `break`; any other `RuntimeError` → the unknown-error message; neither propagates out of the app | monkeypatch `optim.local.minimise` |

**UI test seam.** `get_files`, `get_all_settings` and `get_minimiser_settings` render widgets as a side effect of returning values, so the load-bearing UI tests are the pure-function ones (SET-4, SST-4, SST-5, SU-1, SFL-4); AppTest exists to prove the wiring, not the arithmetic. Keep AppTest assertions behavioural — returned values, raised exceptions and files written — rather than markup, because Streamlit is a floor-pinned dependency (`streamlit>=1.45.1`) and markup assertions rot on upgrade.

---

## 8. Priority roadmap

| Phase | Content | Exit criteria |
|---|---|---|
| **0. Scaffold** (~0.5 day) | `tests/` tree, `conftest.py`, `DATA_DIR`, markers, pyproject pytest/coverage config, dev extras, one `test_import_smoke` that imports every core module (catches JIT/signature breakage), `tests/data/README.md` | `uv run pytest` runs and the smoke test passes on CPU |
| **1. Numerical core** (~2–3 days) | ZM-1…ZM-11, ST-4, ST-7/ST-8 (`space_group_only_structure`), ST-2 (synthetic populated Structure), INT-1…INT-7 (including INT-3a–c), ZC-1…ZC-7, CH-1…CH-4, RS-1…RS-5, OL-1…OL-5, OS-1. Tests needing a populated `Structure` use the synthetic `toy_pawley`/`toy_structure`/`sg_structure` fixtures from §6 — **not** the DASH-derived `dash_structure`, which arrives in Phase 2 | All P0 unit tests green; 20 of 22 hard-coded SGs cross-checked against the fallback, with SG 5/88/148 pinned per §4.2.1 |
| **2. Structure + data I/O** (~2 days) | ST-1…ST-16, TP-1…TP-8, FD-1…FD-8, FC-1…FC-3, CH-5 | DASH end-to-end `Structure` construction pinned; JSON round-trip; CIF write/parse round-trip |
| **3. Optimiser + baselines** (~2 days) | OL-6…OL-16, SW-1…SW-13, baseline generation script + 6 baseline suites (§4.4) | Fast `minimise` smoke improves χ²; baselines committed with metadata |
| **4. Secondary parsers & edges** (~1–1.5 days) | FG-*, FT-*, FS-*, FC-4/FC-5, MG-1…MG-3, CL-1, all `xfail_bug` pins from §9 | Synthetic fixtures cover GSAS/TOPAS/SHELX; multiGPU merge logic tested without GPUs |
| **5. CI + coverage** (~0.5–1 day) | CI workflow (CPU runner, `-m "not gpu and not slow"`), optional GPU job, coverage report, README section on running tests | CI green; coverage measured; documented commands |
| **6. UI (lower priority)** (~1.5–2 days) | SET-1…SET-7, SST-1…SST-6, SFL-1…SFL-6, SPL-1…SPL-3, SU-1…SU-5, APP-1…APP-5, plus the UI fixtures in §6. All `ui`-marked; APP-3 also `slow` | The pure UI mapping tests pass with no widgets rendered; the AppTest render smoke passes headlessly; the end-to-end example run (APP-3) produces a download link on CPU. **This phase is additive — it can be deferred or dropped without affecting the core DoD** |

Estimated total: **9.5–13 working days** for one developer familiar with the code — 8–11 for the core (dominated by GSAS/TOPAS/SHELX fixtures and baseline review) plus 1.5–2 for the UI in Phase 6, which is deliberately last and independently droppable.

---

## 9. Candidate defects and quirks to pin during triage

These were found by reading the code (and, where marked ✅, verified by running the current logic against shipped data). D20–D22 additionally come from `sg_oracle_probe.py`, which ran the production intensity code against the production fallback for all 22 hard-coded space groups (§4.2.1). **None should be fixed as part of writing the tests**; each gets a pinning test — `@pytest.mark.xfail(reason="Dn", strict=True)` where it is a defect, the `characterisation` marker where it is merely surprising. See §5.2 for why the `xfail_bug` tag alone is not enough.

| ID | Location | Finding | Confidence |
|---|---|---|---|
| D1 | `z_matrix.remove_H_from_zm` (`n_H_connected`) | H counts per non-H atom are misaligned: the raw 1-indexed bond connection is used as a 0-indexed array index, then H rows are masked out. Verified on `FOGVIG03_1` and `CURHOM_2_13_tors` (e.g. FOGVIG03 as-written `[0,0,2,2,…]` vs intended `[0,2,2,2,…]`). Affects `absorb_H_Z_increase` and `absorb_H_occu_increase` | ✅ verified |
| D2 | `Structure.add_restraint` | The ZM-indexed paths are broken: integer `zm` values are never appended to `zms`; the string path can hit `self.zmatrices[i][...]` (`Z_matrix` is not subscriptable) and `zip([zms, atoms])` iterates the two lists themselves. Only the atom-name path works | ✅ by reading |
| D3 | `zm_to_cart.py` | `zm_to_cart_writer` and `unrolled_module_writer` are defined twice (lines 270/311 shadowed by 400/441). The first pair is dead code; edits there have no effect | ✅ by reading |
| D4 | `Swarm.get_initial_positions` | `method="uniform"` samples torsions in `[−1,1]` whereas `"latin"` scales them to `[−π,π]` | ✅ by reading |
| D5 | `files/topas.py` | `dspacing`/`twotheta` are collected as strings and end up as NumPy string arrays; `Structure.add_data(source="topas")` never sets `data_resolution`; `get_data_related_tensors(verbose=True)` would call `np.sin` on strings | ✅ by reading |
| D6 | `optim/local.minimise` | `Structure.ignore_H_atoms` is set to `False` for the final χ² computation and restored afterwards, but there is no `try/finally`; an exception mid-run leaves the flag mutated | ⚠️ likely |
| D7 | `tensor_prep.get_all_required_tensors` (`from_CIF=True`) | Reads `Structure.CIF_dw_factors`, but `files.get_CIF_atomic_coords_and_species` only sets it when `add_CIF_dw_factors=True`, while `Structure.get_coeffs_dwfactors_occus` writes `Structure.cif_dwfactors` (lowercase). Inconsistent attribute names | ⚠️ likely |
| D8 | `optim/local.update_learning_rate` | `"array"` error branch uses `exit()` and the inverted comparison `len(learning_rate) < i`; also `adjust_lr_1_cycle` divides by `final//2` and `num_iterations-final` without guarding small/zero values | ✅ by reading |
| D9 | `Swarm.get_new_velocities` | The global-update branch **appends** to `best_subswarm_chi2` (making it a list of lists) while the per-subswarm branch **replaces** it with a flat list — the attribute's type changes with the code path | ✅ by reading |
| D10 | `chi2.calc_int_chisqd` | Divides by `n_peaks − 2`, undefined for ≤2 reflections; relevant when tests use tiny datasets | ✅ by reading |
| D11 | `Structure.add_data` + `optim/local.minimise` | Single-crystal DASH data sets `source="dash single crystal"`, but the profile-χ² block tests `source.lower() == "dash"`, so profile χ² is silently skipped | ✅ by reading |
| D12 | `files/dash.read_DASH_sdi` | Paths are built with `os.path.join(os.getcwd(), directory, …)`, so results depend on the process working directory | ✅ by reading |
| D13 | `files/dash.read_DASH_sdi` | `.strip(".\\")` strips characters rather than a suffix; filenames ending in `.` or `\` would be mangled | ⚠️ likely |
| D14 | `optim/local.find_learning_rate` | `multiplication_factor=None` heuristic mixes in the final trial value; branches are hard to exercise without crafted losses — pin with monkeypatched losses | ✅ by reading |
| D15 | `files/shelx.get_data_from_ins` | Wavelength is taken from `CELL` field 1 (the `a` axis) rather than a dedicated wavelength field | ⚠️ likely |
| D16 | `pyproject.toml` | `gallop/optim/local.py` imports `matplotlib.pyplot` but `matplotlib` is not a declared dependency (present only transitively in `uv.lock`) | ✅ by reading |
| D17 | `pyproject.toml` | `gallop/files/__init__.py` imports `monty.io.zopen`; `monty` is not declared (transitively available via pymatgen) | ✅ by reading |
| D18 | `README.md` | Documentation references `chi2.calc_chisqd`, which no longer exists (now `calc_int_chisqd`); the README example pairs Famotidine data with an unrelated ZM. Tests will pin the real API names | ✅ by reading |
| D19 | `intensities.calculate_intensities` | Summary row: 22 hard-coded space groups, the rest fall back. Superseded by the empirical probe — 20 branches verified equal, 3 have pinned exceptions (D20–D22). INT-3 is the ongoing guard against transcription errors | n/a (summary) |
| D20 | `intensities.calculate_intensities`, SG 5 (C2) branch (`intensities.py:156-173`) | Returns **non-zero intensities for systematically absent reflections** (h+k odd): the branch keeps only the two-fold pairing term and drops the C-centring parity term that its own comment shows (`cos(2π(h+k)/4)`). On allowed h+k even reflections it matches the fallback exactly. Low practical impact because Pawley data contain no absent reflections | ✅ probed |
| D21 | `intensities.calculate_intensities`, SG 88 (I4₁/a) branch (`intensities.py:399-414`) | Disagrees with the symmetry-expansion fallback **on allowed reflections** (relative deviation ≈ 1), i.e. the fast path and the fallback give different intensities for the same SG 88 structure — only one can be right. Setting/origin convention is the likely explanation, matching the D22 pattern | ✅ probed; needs author adjudication |
| D22 | `intensities.calculate_intensities`, SG 148 (R-3) branch (`intensities.py:438-471`) | Branch is documented as using **rhombohedral coordinates** (`intensities.py:440`), but `Structure.get_affine_matrices` and the fallback use pymatgen `SpaceGroup.from_int_number(148)` = **hexagonal** setting, so the two can never agree. The commented-out hexagonal alternative (`intensities.py:455-470`) also fails to reproduce the fallback, so it is not a verified fix | ✅ probed |
| D23 | `streamlit_utils/settings.py` PO axis (`180-191`) → `streamlit_utils/structure.py:102` | If the user ticks "Include PO correction" and types an unparseable axis, the code writes "Invalid PO axis!" but never sets `all_settings["PO_axis"]`; `get_minimiser_settings` then raises `KeyError` when the run starts. The guard covers the *missing key* case but not the *invalid input* case | ✅ by reading |
| D24 | `streamlit_utils/files.py` upload path (29-110) | Uploads are written into the process CWD under their uploaded filename, so an upload can overwrite an existing same-named user file — and with "Remove uploaded files" ticked, that file is then deleted. `data.decode("utf-8")` also raises `UnicodeDecodeError` on non-UTF-8 input | ✅ by reading |
| D25 | `streamlit_utils/files.py:get_zipname` (181) | The zip filename is assembled with backslash-continuation whitespace and then `.replace(" ","")`, which strips spaces from the structure name too ("Famotidine form B" → "FamotidineformB"); the download filename uses `zipname.split(date)[1].strip("\\").strip("_")`, i.e. character stripping rather than suffix removal | ✅ by reading |
| D26 | `streamlit_utils/structure.py:get_minimiser_settings` angle restraints (~110-135) | Two inconsistent input formats: the 5-field variant maps `atom1=r[1], atom2=r[0], atom3=r[1], atom4=r[2]`, so `atom2` and `atom3` are the same atom and the restraint cannot describe an angle; the 6-field variant maps `r[0..3]` to atoms 1-4 with value/weight in `r[4]`, `r[5]`. Needs author adjudication on which format the dashboard emits | ⚠️ likely defect |
| D27 | `streamlit_utils/settings.py:save_settings` (55) | Creates `GALLOP_user_settings` in the CWD when `filedir/user_settings` is missing, but always writes to `filedir/user_settings` — the CWD directory is dead code, and writing inside an installed package can fail on a read-only installation | ✅ by reading |
| D28 | `streamlit_utils/__init__.py:browse_solved_zips` (176) | Calls `datetime.strptime(s, "%Y-%b-%d")` on every entry of `GALLOP_results/` without filtering to directories, so a single stray file or non-conforming directory name raises `ValueError` and breaks the "View previous results" page | ✅ by reading |
| D29 | `streamlit_utils/__init__.py:instructions` (234) + `gallop_streamlit.py:29-30` | Reads `./help.md` relative to the CWD (breaks when the app is started outside the repo root) and is currently unreachable because its call site is commented out. Not tested — decide whether to delete or restore it | ✅ by reading |

---

## 10. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| `@torch.jit.script` functions cannot be monkeypatched or introspected like normal Python functions | Test design friction | Test them through their public wrappers; where mocking is needed, patch the *calling* module (e.g. `optim.local.intensities.calculate_intensities`) rather than the JIT function |
| Float32 GPU numerics are not reproducible run-to-run | Flaky golden tests | Golden tests run on CPU with fixed seeds; GPU tests assert structural/range properties or use `rtol=1e-3` |
| `Structure` is mutated in place by `add_data`, `generate_intensity_calculation_prefix`, `get_total_degrees_of_freedom`, `minimise` | Cross-test contamination | Function-scoped `Structure` fixtures; never module/session-scope a mutable structure |
| `files.save_CIF_of_best_result` and friends write into the CWD | Tests polluting the repo, filename collisions | Always `monkeypatch.chdir(tmp_path)`; assert exact filenames |
| Shipped example data may be regenerated/replaced during the update | Baseline and parser tests break for the wrong reason | Pin file hashes in `tests/data/README.md`; keep synthetic fixtures for parser edge cases so shipped data is used only where its content is the point |
| Streamlit is a floor-pinned dependency (`>=1.45.1`), and AppTest/widget APIs are version-sensitive | UI assertions become flaky or wrong after an upgrade | Prefer pure-function tests for all mapping logic; keep AppTest assertions behavioural (values, exceptions, files) rather than markup; the whole UI suite is `ui`-marked and excluded from the core DoD, so an upgrade cannot block the core effort |
| UI code writes *and deletes* files in the process CWD (uploads, `GALLOP_results/` zips, `plot*.cif`, `plot*_anim.html`, `*_chisqd_*` cleanup, settings JSON) | Tests could delete repository files or cross-contaminate each other | Every UI test runs under the `app_cwd` fixture (`tmp_path` + `monkeypatch.chdir`); SFL-5 explicitly asserts which files are removed and that non-matching files survive; SU-5 monkeypatches `os.system` so the reset helper is never executed |
| `get_files` returns a 15-element positional tuple unpacked inline by the app, with no contract | A reordering refactor breaks the app silently at runtime | SFL-1 pins the exact order and arity, and APP-1/APP-3 would fail loudly on a mismatch |
| Baselines capture bugs as "correct" | Tests obstruct legitimate fixes | Mark baseline tests `regression_baseline`; document in each test that values encode *current* behaviour, with a comment pointing at the relevant D-number where applicable |
| Synthetic GSAS/TOPAS/SHELX fixtures may not match real-world file variants | False confidence in parsers | Clearly scope them as *contract* tests (keys, shapes, dtypes) rather than format-completeness tests; ask the author to supply one real anonymised file per format if available |
| Large `n_particles`/`n_reflections` defaults make integration tests slow | Suite becomes unusable locally | Integration tests always override `n_samples`, `n_iterations`, `n_reflections`; `slow` marker for anything above ~2 s |
| `pytest` not yet installed (env install deferred) | Can't run anything yet | Phase 0 adds dev extras; owner installs env separately |

---

## 11. Definition of done

1. `uv run pytest -m "not gpu and not slow"` passes on a CPU-only machine from a clean checkout.
2. `uv run pytest` (full suite) passes on the GPU dev machine; `gpu`-marked tests skip cleanly where CUDA is absent.
3. Every **P0** ID in §7 has at least one test; every **P1** ID has at least one test or a documented deferral in `tests/data/README.md`.
4. 20 of the 22 hard-coded space groups are cross-checked against the symmetry-expansion fallback with an equality assertion (INT-3), and at least two fallback-only space groups are covered. The three exceptions are pinned exactly as specified in §4.2.1: SG 5 absence behaviour (INT-3a), SG 88 disagreement (INT-3b), SG 148 setting disagreement plus the unverified commented hex form (INT-3c).
5. Every **defect** row in §9 (D1–D18, D20–D22) has a pinning test that names its D-number and carries either `@pytest.mark.xfail(strict=True)` or the `characterisation` marker. D19 is an explicitly exempt summary row.
6. Baseline suites from §4.4 are committed with metadata and a documented regeneration command.
7. Coverage is measured for `gallop` core; the UI package is reported separately and is **not** gated, since Phase 6 is additive.
8. The **core** suite (Phases 0–5) imports no `streamlit` and passes on a machine with Streamlit absent; only `ui`-marked tests (Phase 6) import it.
9. *(Phase 6 only — optional)* All SET/SST/SFL/SPL/SU IDs are covered, APP-1/APP-2 render headlessly, APP-3 produces a download link on CPU, and every defect row D23–D29 has a pinning or characterisation test. Dropping Phase 6 does not invalidate items 1–8.

---

## 12. Open questions for review

1. **Env extras:** OK to add `pytest`, `pytest-cov`, `pytest-xdist` to `[dependency-groups].dev` in Phase 0? Any objection to `pytest-xdist` (parallel workers) given torch/JIT memory use?
2. **CI target:** is a CPU-only CI runner sufficient, with GPU tests run manually? If a GPU runner is available, MG-4 and a full `minimise` run can be part of CI.
3. **Baseline regeneration:** should baseline files be regenerated automatically on a dedicated branch after the update, or should they be reviewed by hand per suite? (Recommend hand review of diffs — that is the point of the exercise.)
4. **Broken-behaviour policy:** confirm that D1/D2/D3/D4/D5/D8/D9/D11 should be *pinned as-is* (xfail/characterisation) and fixed in the update, not during test writing.
5. **Real fixtures:** can you supply one anonymised real `.gpx`, one TOPAS output and one SHELX `.ins`/`.hkl` pair? Synthetic fixtures will pin the contract but not real-world format quirks.
6. **DASH single-crystal path:** is D11 intentional (profile χ² not meaningful for single-crystal data) or an oversight? Affects whether the test asserts or xfails.
7. **Coverage gate:** do you want a hard `--cov-fail-under` threshold once Phase 5 lands, and if so at what level?
8. **SG 88 / SG 148 authority:** for I4₁/a and R-3, the hard-coded branches disagree with pymatgen's standard-setting symmetry expansion (D21/D22). Which is authoritative for data loaded through `add_data` from DASH or GSAS-II — does the branch assume a setting those programs actually emit, or is the fallback the only correct path? That determines whether D21/D22 are real defects or deliberate setting choices, and whether the tests should assert the branch or deliberately pin its disagreement.

9. **UI priority / pull-forward:** Phase 6 is planned as additive and droppable. Do you want the two schema-protecting pure tests (SET-4, SST-4) pulled forward into Phase 2/3 rather than waiting for Phase 6, since settings-schema drift breaks the *core* through `get_minimiser_settings` regardless of the UI?
10. **Streamlit version policy:** is `streamlit>=1.45.1` deliberately a floor? If the update will move it, should the UI suite assert behaviour only (recommended, and already the plan) or should the dev group pin an exact version for reproducibility?
11. **`save_settings` location (D27):** should settings be saved into the installed package directory, or into a user-writable location (platform data dir or CWD)? This changes both behaviour and the test.
12. **Angle-restraint UI format (D26):** does the dashboard emit 5-field or 6-field angle restraints? The 5-field branch duplicates an atom and cannot describe an angle, so one of the two paths is likely dead or wrong.

---

## Appendix D — Change log (post-audit revision)

This document was reviewed by an independent adversarial auditor and, for its central claim, verified by direct experiment. Both are recorded here so the provenance of every correction is traceable.

### D.1 Provenance

| Item | Detail |
|---|---|
| Adversarial audit | `reviewer` subagent, fresh context, high thinking. First pass timed out at the 30-min deadline with no output; a pseudo-resume continued from the same session and completed (run `707df2c6`). Report artifact: `.pi/agent/sessions/…/subagent-artifacts/outputs/707df2c6-ce4c-463f-b643-0cad9ec42ab6/testing_plan_audit.md` |
| Empirical probe | `sg_oracle_probe.py` (repo root), run with `.venv/bin/python` against the installed venv (torch 2.7.1+cu126, pymatgen, CPU). Result: 20/22 branches exact (≲1e-14), SG 5 absence-only deviation, SG 88 and SG 148 genuine disagreement on allowed reflections; fallback sanity-checked at 24–192 symmetry operations |

### D.2 Corrections applied

| # | Source | Change |
|---|---|---|
| 1 | Audit F1 + probe | §4.2, §11.4 and INT-3 no longer claim all 22 SGs are directly cross-checkable. New §4.2.1 records the measured per-SG status and the automatic absence-filtering requirement. INT-3 reworked; INT-3a/3b/3c added for SG 5/88/148 |
| 2 | Probe (new) | D20 (SG 5 returns non-zero for absent reflections), D21 (SG 88 disagrees on allowed reflections), D22 (SG 148 rhombohedral-vs-hexagonal, commented hex form unverified). §3.1 and D19 updated; §12 question 8 raised |
| 3 | Audit F7 | §5.2 now states that a registered `xfail_bug` marker does not make a test xfail; ZM-4, ST-16, ZC-10, OL-16 and the D20–D22 pins require `@pytest.mark.xfail(strict=True)` |
| 4 | Audit F2 | §8 Phase 1 no longer depends on Phase-2 DASH fixtures: ST-2/ST-7/ST-8/INT-3*/CH-4 use synthetic `toy_structure`/`sg_structure`/`space_group_only_structure` fixtures, all added to §6 |
| 5 | Audit F3 | OL-16 tightened: the monkeypatched failure must occur on the **final** intensity call (after `local.py:741`), otherwise the test is vacuous. The plan's old "mid-run" wording was wrong |
| 6 | Audit F4 | §11.5 now applies to defect rows only; D19 explicitly exempt as a summary row |
| 7 | Audit F5 | §5.3 notes that `pyproject.toml:59-62` already defines `[dependency-groups] dev`; the test extras must be merged, not added as a second key |
| 8 | Audit F6 | CL-1's missing-script assertion removed and marked unverifiable (the guard only triggers if the package itself is absent) |
| 9 | Audit F8 | Coverage gaps closed: `Structure.__repr__` given an explicit deferral, and `DASHCifWriter.ciffile`/`__str__` folded into FC-2 (both new rows in §7.18) |
| 10 | Audit F9 | INT-3 reworded: prefixes and affine matrices are outputs of one `Structure` per SG, not free parameters; setting consistency for the C-centred groups is now measured rather than assumed |
| 11 | Probe | Empirical results are documented as facts in §4.2.1 rather than deferred to "verify at run time" |

### D.3 Audit items confirmed, no change needed

Line references in §7 and §9 were checked symbol-by-symbol and are exact (`z_matrix.py` included: 35, 89, 102, 117, 137, 159, 220, 290, 361, 381, 431). D1–D3, D5–D9, D11–D13, D15, D16 are accurate, including D1's FOGVIG03 example (`[0,0,2,2,…]` vs intended `[0,2,2,2,…]`), re-derived independently. The 22-SG enumeration, TP-1 index-block layout, `init_cart_coords` only at `dof == 7`, the NumPy/Torch NeRF equivalence, and the MG-1/MG-2/OL-16 monkeypatch targets were all confirmed. Example-data facts (FOGVIG03 = 35 atoms/15 H; CURHOM_1 single Cl; Famotidine SG 14:b1, Pawley χ² 5.24) match.

---

## Appendix E — Change log (UI scope expansion)

Scope was expanded on request to include the Streamlit layer at lower priority. This appendix records the additions, plus the one plan-level statement that had to be reversed and one suspected defect that probing disproved.

### E.1 What changed

| # | Change |
|---|---|
| 1 | §2: `gallop/streamlit_utils/*` and `gallop/gallop_streamlit.py` moved from *out of scope* to in scope at lower priority. Browser-level testing (Selenium/Playwright/visual regression) explicitly stays out of scope; Streamlit's own `AppTest` harness is the ceiling |
| 2 | §3.1: UI inventory added (~1.6k lines) plus the observation that `streamlit.testing.v1.AppTest` is available in the pinned streamlit 1.45.1 |
| 3 | §3.2: UI fixture gap recorded |
| 4 | §4.2: UI oracle row added — pure-function extraction, AppTest, and the settings schema contract |
| 5 | §5.2/§5.3: the `ui` marker added and registered |
| 6 | §6: five UI fixtures added — `app`, `app_examples`, `settings_factory`, `fake_upload`, `app_cwd` |
| 7 | §7.19–§7.24: new catalogue of 36 IDs — SET-1…7, SST-1…6, SFL-1…6, SPL-1…3, SU-1…5, APP-1…5 — with SET-4 and SST-4 called out as the two that matter most, because they protect the core from settings-schema drift |
| 8 | §7.18: the Streamlit exclusion rows struck through and redirected to the new sections |
| 9 | §8: Phase 6 added (~1.5–2 days, explicitly droppable); total estimate revised from 8–11 to 9.5–13 working days |
| 10 | §9: D23–D29 added — PO-axis `KeyError`, CWD upload overwrite/delete, zip filename mangling, angle-restraint format ambiguity, settings written into the package directory, results-browser `ValueError`, unreachable `instructions` |
| 11 | §10: three UI-specific risks added — Streamlit version sensitivity, destructive CWD file handling, and the 15-element positional tuple contract |
| 12 | §11: items 7–8 corrected so the *core* suite still runs with Streamlit absent and UI coverage is never gated; item 9 added as the optional Phase 6 acceptance criteria |
| 13 | §12: four UI questions added — priority/pull-forward, Streamlit version policy, settings save location, angle-restraint format |

### E.2 Reversed statement

§11 previously read *"No test imports `streamlit`; the suite runs with Streamlit absent."* That is now narrowed to the core suite (Phases 0–5): only `ui`-marked tests import Streamlit, so no core gate depends on the UI addition.

### E.3 Probed and found NOT to be a defect

* **Upload line-ending round trip** (`streamlit_utils/files.py:96-101`): `StringIO(...).read().split("\r")` followed by `writelines` was initially suspected of corrupting LF-only files (the shipped example data and anything from `.gitattributes` normalisation is LF-only). Probing all three conventions on 2026-09-21 showed the round trip is content-safe: LF input is written back verbatim, and CRLF/CR input is normalised to LF. Recorded as SFL-2 behaviour rather than a defect.
* **`PO_axis` absent from `Default.json`**: guarded explicitly at `settings.py:180-183`, so the missing key is intentional and handled. The genuine issue in that area is the *invalid input* path (D23), not the schema gap.
