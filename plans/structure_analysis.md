# GALLOP — Structural & Architectural Analysis

*An architecture review of the repository, followed by a target design and a
hard-break migration plan for a fully typed v0.2.0.*

---

## 0. Status of this document

**Revision 3.** This document has been through three passes and one adversarial
audit. Read this section before trusting anything below.

| Revision | What happened |
|---|---|
| **1** | Single-pass analysis. 30 findings, a conservative additive plan. |
| **Audit** | An independent reviewer agent verified every factual claim and attacked the architecture and plan. It found factual errors, one materially wrong finding, and three load-bearing assumptions contradicted by the code. |
| **2** | Corrections applied; wrong references fixed; plan narrowed and reordered; the F7 "bug" retracted; the wholesale rename withdrawn as churn. |
| **3 (this document)** | **Strategy changed by the maintainer.** The compatibility constraint that made revision 2 conservative has been dropped in favour of a single hard break. Pydantic, jaxtyping and strict typing are now in scope. The target architecture and migration plan are rewritten accordingly; the findings (the evidence base) are retained. |

**Decisions taken (maintainer, this revision):**

1. **Single hard break at v0.2.0.** No compatibility shims, no `gallop.legacy`
   adapter. Old module paths and signatures are deleted, not wrapped.
2. **Pydantic at the boundaries.** Settings, restraint specifications, run
   requests and report summaries are pydantic models. Pydantic never enters
   `core`, `optim`, the optimisation loop, or TorchScript.
3. **Full typing stack.** `jaxtyping` + `beartype` on non-JIT tensor boundaries,
   enabled always (including production); mypy strict on core and lenient on the
   Streamlit app, ratcheted per module; `NewType` unit markers for degrees vs
   radians and d-spacing vs 2θ.
4. **Rename first.** The package layout changes in one isolated mechanical commit
   immediately after the numerical baseline is captured, so everything afterwards
   is written once, in its final home.
5. **Consumer scope.** Only maintainer-controlled consumers must survive: the
   README, the Colab/Kaggle notebooks and the blog examples are updated as part
   of the release.

**What the hard break does *not* fix.** TorchScript's type constraints,
multiprocessing pickle constraints, CUDA non-determinism, and the near-total
absence of space-group reference data (F33) are properties of the runtime and the
repository, not of the API. They survive every decision above and are carried
forward explicitly in §6.7.

---

## 1. What the project is

GALLOP is a GPU-accelerated crystal structure determination package (powder
diffraction / SDPD). It combines particle-swarm global search with a PyTorch
gradient-based local optimisation of molecular fragments described by Z-matrices.
It has three faces:

1. **A scientific library** — data parsing, symmetry expansion, scattering
   factors, structure-factor and χ² evaluation (`Structure`, `Swarm`,
   `optim.local.minimise`, plus lower-level tensor/intensity functions).
2. **A browser application** — a Streamlit UI that wraps the library
   (`gallop_streamlit.py` + `streamlit_utils/`).
3. **A distribution** — console entry point `gallop-ui`, Windows batch
   installers, packaged example data.

7,666 lines of Python across 26 files. The bulk of the science lives in a small
number of large modules.

---

## 2. Repository snapshot (pre-rename)

Paths below are the **current** layout, referenced throughout §5. The target
layout is in §6.2.

| Path | Lines | Role |
|---|---:|---|
| `gallop/structure.py` | 782 | The central `Structure` object: data, symmetry, Z-matrix registry, scattering factors, restraints |
| `gallop/optim/local.py` | 819 | Learning-rate schedules, loss functions, the 511-line `minimise()` |
| `gallop/optim/swarm.py` | 601 | `Swarm` PSO class, initial sampling, MDB/KDE torsion sampling |
| `gallop/tensor_prep.py` | 583 | Builds all PyTorch tensors from a `Structure` |
| `gallop/zm_to_cart.py` | 534 | Z-matrix → Cartesian (JIT) + runtime code generation |
| `gallop/intensities.py` | 509 | Structure factors; 22 space-group branches |
| `gallop/files/__init__.py` | 478 | CIF writing (`DASHCifWriter`), result/trajectory output, re-exports parsers |
| `gallop/files/{dash,gsas,topas,shelx}.py` | 788 | Input parsers, one per external program |
| `gallop/z_matrix.py` | 467 | Z-matrix parsing, H-stripping, geometry |
| `gallop/multiGPU.py` | 164 | Multiprocessing across GPUs; result dict re-assembly |
| `gallop/chi2.py` | 212 | χ² (intensity & profile) + CIF-based χ² |
| `gallop/optim/restraints.py` | 88 | Restraint penalty terms |
| `gallop/optim/__init__.py` | 42 | `seed_everything` + re-exports |
| `gallop/cli.py` | 23 | `gallop-ui`: shell out to `streamlit run` |
| `gallop/gallop_streamlit.py` | 245 | Streamlit page + the main GALLOP run loop |
| `gallop/streamlit_utils/*` | 1,315 | UI-only helpers: files, plots, settings, structure glue |
| `gallop/{user_settings,example_data}` | — | Packaged settings & example data |

*(Counts are `wc -l`; files without a trailing newline report one fewer than the
last line number.)*

Notable: **there is no orchestrator.** The "GALLOP run loop" exists in
`gallop_streamlit.py:122-244`, in a different form in `multiGPU.minimise`, and
again (as documentation, one example of which is broken — F31) in the README.

---

## 3. Current architecture

### 3.1 Dependency layers (as built)

```
        ┌──────────────────────────────────────────────────────────┐
  UI    │ gallop_streamlit.py  →  streamlit_utils/*                │
        │   (files, plots, settings, structure-glue)               │
        └───────────────┬──────────────────────────────────────────┘
                        │ imports (one direction, but via wide surface)
        ┌───────────────▼──────────────────────────────────────────┐
  core  │ optim/ (local, swarm, restraints)                        │
        │ chi2 · intensities · zm_to_cart · tensor_prep            │
        │ structure  ·  z_matrix  ·  files/ (parsers + CIF writer) │
        └──────────────────────────────────────────────────────────┘
```

Observations:

- Import direction is broadly sane (UI → core), **but** the UI also performs
  core configuration decisions (F2), so the boundary is not a real seam.
- `files/` conflates three responsibilities: **reading** external formats,
  **writing** CIFs, and **presentation** (py3Dmol visualisations,
  `files/__init__.py:20`, `:415-470`).
- `multiGPU.py` sits beside the core and reimplements result handling that
  belongs with the core result type (F11).

### 3.2 Data flow of one GALLOP run

```
 external .sdi/.gpx/.out/.hkl + Z-matrices
        │
        ▼
 structure.add_data(...)        # parser returns dict → setattr onto Structure
 structure.add_zmatrix(...)     # eager parse + geometry in Z_matrix.__init__
        │
        ▼
 Swarm.get_initial_positions()  # Latin hypercube / KDE sampling
        │
        ▼
 local.minimise(Structure, external, internal, **settings)
        │
        ├─ tensor_prep.get_all_required_tensors(...)   # numpy→torch, nested dict
        │      └─ Structure.generate_intensity_calculation_prefix()  ×2
        ├─ loop: zm_to_cart → intensities → chi2 → loss → backward → step
        └─ post-hoc: re-build tensors with H atoms for "chi2 with H",
                    profile χ², MD factor, save CIF
        │
        ▼
 result dict ──► swarm.update_position() ──► next iteration
        │
        ▼
 files.save_CIF_of_best_result(...)
```

Everything flows through two untyped containers: the mutable `Structure` object
and the `result` **dict** (keys `"external"`, `"chi_2"`, `"GALLOP Iter"`,
`"MD_factor"`, …). Neither has a schema.

### 3.3 Public surface users touch

From the README (partially stale — F31):

```python
from gallop.structure import Structure
from gallop.optim import local, Swarm
mystructure.add_data(...); mystructure.add_zmatrix(...)
swarm = Swarm(mystructure, n_particles=10000, n_swarms=10)
settings = local.get_minimiser_settings(mystructure)
settings["n_iterations"] = 500
lr = local.find_learning_rate(...)
result = local.minimise(mystructure, external=..., internal=..., **settings)
external, internal = swarm.update_position(result=result)
```

Every name in that snippet changes in v0.2.0 (§6.2, §8 Phase 1). Because the
consumers are maintainer-controlled (§0, decision 5), this is a documentation
task rather than a compatibility problem.

---

## 4. What is working well

Worth preserving, and worth stating explicitly:

- **The scientific layering is real.** `tensor_prep` → `zm_to_cart` →
  `intensities` → `chi2` is a clean conceptual pipeline with single
  responsibilities per module (even where individual functions are large).
- **`torch.jit.script` is used deliberately** on hot numerical kernels for GPU
  performance — a considered choice, not accidental complexity. It does constrain
  the design (§6.6).
- **The data-source abstraction is in the right place**: one parser module per
  external program, all returning the same conceptual set of arrays.
- **The UI is separated at the import level** (`streamlit_utils` is not imported
  by `gallop/__init__.py`), which makes a front-end swap realistic.
- **Settings are externalised to JSON** (`user_settings/Default.json`).
- **Docstrings are substantial** on the core API, with argument descriptions,
  defaults and rationale.

---

## 5. Findings

Grouped by theme; each states the issue, why it matters, and the evidence.
Severities are as assessed *after* the audit.

**On the count:** F1–F33 describe roughly 20 distinct issues, because some are
separate symptoms of one cause (F2/F12; F3/F11; F4/F27; F6/F7/F18). The grouping
is deliberate — each has a distinct fix.

### A. Boundaries and coupling

**F1 — Two modules named `structure`.** `gallop/structure.py` (domain object)
and `gallop/streamlit_utils/structure.py` (UI glue). Only context distinguishes
them in tracebacks. *Severity: low.* Resolved by the rename (§6.2).

**F2 — UI code makes core decisions.** `streamlit_utils/structure.py:69-161`
(`get_minimiser_settings`) translates UI state into the core settings dict —
device selection, reflection counts, restraint registration, learning rate, PO
axis. Core policy living in the front-end. *Severity: high.* Resolved by
splitting `RunSettings` from `UIState` (§6.4).

**F3 — No orchestration API; the run loop is duplicated.** The same
"local-optimise → swarm-update → randomise-worst → toggle-shadowing" loop appears
in `gallop_streamlit.py:122-244` and conceptually in `multiGPU.minimise:57-164`.
*Severity: high.* Fixed by `gallop.api.runner` (§8 Phase 3).

**F4 — Eager, heavyweight package import.** `gallop/__init__.py:1-9` imports
everything eagerly; `optim/__init__.py` pulls `local`, which imports
`matplotlib.pyplot` at module scope (`optim/local.py:11`); `files` imports
`py3Dmol` at module scope (`files/__init__.py:20`). *Severity: medium.* Fixed in
§8 Phase 8.

### B. `Structure` and shared mutable state

**F5 — `Structure` declares 47 attributes, 40 of them unset.** `structure.py:73-146`
declares 47 (29 `None`, 11 `[]`); parsers and deserialisation inject more via
`setattr` (`structure.py:201`, `:204`, `:207`, `:209`, `:210`, `:261`, `:272`,
`:279`, `:284`). *Severity: high.* Fixed by decomposition (§8 Phase 6); the
pydantic boundary in Phase 2 gives it a typed front door in the meantime.

**F6 — The optimiser mutates the `Structure` it was given.**
`local.minimise` flips `Structure.ignore_H_atoms = False` (`local.py:737-738`),
recomputes, restores (`local.py:752`). `tensor_prep` writes index attributes onto
the structure (`tensor_prep.py:180-183`). *Severity: medium-high.* The toggle is
deliberate and correctly restored; the cost is coupling and the JSON round-trip
forced on `multiGPU` (`multiGPU.py:35-37`, `:51`). Fixed in Phase 6.

**F7 — Two names for the same concept, one of them dead.** `self.cif_dwfactors`
(`structure.py:129`, written `:477`); a different name `CIF_dw_factors` is set in
`files/__init__.py:60-65` and read in `tensor_prep.py:382`. *Severity: low,
cosmetic.* **Revision 1 called this a data-loss bug; that was wrong.** Both are
instance attributes and `to_json` iterates `self.__dict__`
(`structure.py:163`), so `CIF_dw_factors` is serialised and restored normally. The
lowercase name is dead code. Rename for clarity; it is not a bug.

**F8 — `add_data` fails silently.** With an unrecognised `source`,
`structure.py:287-291` prints five lines and returns; `self.source` stays `None`
and the failure surfaces later as an `AttributeError`. The docstring omits
`hklfile` and SHELX. *Severity: medium.* Fixed by the parser registry (§8 Phase 2).

### C. Duplication and dead code

**F9 — `zm_to_cart.py` defines two complete copies of two functions.** The
second `zm_to_cart_writer` (`:400`) and `unrolled_module_writer` (`:441`) shadow
the first (`:270`, `:311`); the dead first copies span lines 270–399 (~130 lines).
*Severity: medium.* Fixed in §8 Phase 4.

**F10 — Repeated blocks.** Identical `torsion_shadowing` `if`/`else` bodies
(`local.py:535-542`); the intensity→χ² call pair repeated four times across
PO/profile combinations (`local.py:627`, `:629`, `:633`, `:635`).
*Severity: low.* Fixed in §8 Phase 3.

**F11 — Result assembly duplicated out of band.** `multiGPU.minimise:120-160`
reimplements per-key merging of the `result` dict; `save_CIF_of_best_result`
reads the same dict by string key (`files/__init__.py:266-279`, `:318-330`).
*Severity: medium.* Fixed by `RunResult` (§8 Phase 2).

**F12 — Configuration has three sources of truth.** Defaults in
`optim.local.get_minimiser_settings` (`local.py:24-66`), UI derivation in
`streamlit_utils/structure.py:69-161` and `streamlit_utils/settings.py` (456
lines), and `user_settings/Default.json`. *Severity: high.* Fixed by
`config.RunSettings` (§8 Phase 2).

### D. Size and complexity hotspots

**F13 — Several functions are large enough to be units of work in themselves.**

| Function | Lines | Note |
|---|---:|---|
| `optim.local.minimise` (`local.py:309-819`) | 511 | **39 parameters**; forward pass, logging, LR schedule, CIF saving, profile χ², cleanup |
| `intensities.calculate_intensities` (`intensities.py:67-482`) | 416 | 22-branch `if/elif` on `space_group_number`, plus fallback |
| `Settings.local_settings` (`streamlit_utils/settings.py:123-355`) | 233 | builds every UI widget inline |
| `Structure.add_restraint` (`structure.py:625-781`) | 157 | parsing + validation + indexing |
| `tensor_prep.get_zm_related_tensors` (`tensor_prep.py:12-221`) | 210 | 10 parallel lists for N fragments |
| `DASHCifWriter.__init__` (`files/__init__.py:88-225`) | 138 | |

*Severity: high.* `add_restraint` collapses to a pydantic discriminated union
(§6.4); `minimise` is decomposed in Phase 3; `calculate_intensities` in Phase 7.

### E. Error handling and side effects

**F14 — `assert` used for user-facing validation.** 13 occurrences:
`tensor_prep.py:254`, `:332`, `:372`, `:465`; `structure.py:682`, `:683`, `:685`,
`:703`, `:715`, `:724`, `:738`; `optim/swarm.py:119`;
`streamlit_utils/structure.py:28`. Stripped under `-O`. *Severity: medium.*
Largely replaced by pydantic validation (Phase 2) and explicit exceptions.

**F15 — `exit()` called inside library code.** `optim/local.py:298`, `:554`,
`:560`; `optim/swarm.py:493`. Kills the host process; unpredictable in notebooks,
servers and Streamlit. *Severity: medium-high.* Fixed in Phase 2.

**F16 — `print` is the logging system.** 55 live `print(...)` calls (58
occurrences counting three commented-out lines in `files/topas.py:116-118`).
*Severity: medium-high.* Replaced by `logging` under the ratchet (§8, convention
in §7).

**F17 — The UI reset is a shell-invocation hack.**
`streamlit_utils/__init__.py:72-96` writes `reset.py`/`reset.bat` into the working
directory and runs `os.system("pkill -f streamlit")`. `os.getcwd()` is used for
output (`streamlit_utils/files.py:217`, `gallop_streamlit.py:116`), and DASH
parser sibling files resolve relative to the CWD (`files/dash.py:207-216`).
*Severity: medium.* Fixed in Phase 8.

### F. Serialization

**F18 — Hand-rolled, unversioned JSON serialization.** `Structure.to_json`
(`structure.py:150-180`) encodes attributes as `[value, is_array]` pairs;
`from_json` (`structure.py:181-211`) reverses it and rebuilds `space_group` from
`sg_number` as a side effect. `Z_matrix` duplicates the pattern
(`z_matrix.py:102-136`). No schema version; `multiGPU`'s round-trip
(`multiGPU.py:35-37`) is coupled to `__dict__` shape. *Severity: medium.*
Superseded by the pydantic boundary for external data (§6.4) and a versioned
internal format in Phase 6.

### G. Extensibility

**F19 — Parsers return ad-hoc dictionaries mapped onto the object.** Each of
`files/{dash,gsas,topas,shelx}.py` returns a `dict` whose keys become `Structure`
attributes via `setattr` (`structure.py:261`, `:272`, `:279`, `:284`). No shared
type, no contract, no registry; dispatch is an `if/elif` on a lowercase string
(`structure.py:248-291`). The contracts differ materially: DASH returns
`twotheta`, `sigma`, `unit_cell`, `sg_setting`, `PawleyChiSq`
(`files/dash.py:38-57`); GSAS returns `dspacing` and no `twotheta`
(`files/gsas.py:64-73`), which `tensor_prep` compensates for with a try/except
fallback. `sg_setting`, `unit_cell` and `sigma` are injected but never read.
*Severity: high.* Fixed by the parser registry and `CrystalData` (§6.4).

**F20 — Space-group support is a 22-branch `if/elif`.** A new space group means
editing a 416-line function (`intensities.py:107-438`) that is
`@torch.jit.script`-decorated (`intensities.py:66-70`). There is a good generic
fallback (`intensities.py:~470-478`). *Severity: medium-high.* Fixed in Phase 7,
behind a coverage precondition (F33, §6.7).

### H. Tensor/GPU plumbing

**F21 — Nested, key-popped dictionaries carry the computation.** `tensors` is a
three-level dict; functions take `**tensors["int_tensors"]`; keys are moved
between sub-dicts at runtime (`tensor_prep.py:428-430`). Typo'd keys fail at
runtime on the GPU; shapes are undocumented. *Severity: high.* Fixed by
`TensorBundle` plus jaxtyping at the JIT edge (§6.6).

**F22 — Device/dtype policy is decided ad hoc.** `torch.device(...)` constructed
in 8 places: `multiGPU.py:45`, `optim/local.py:474`, `:745`, `:750`,
`tensor_prep.py:338`, `streamlit_utils/structure.py:87`, `:91`, `:94`.
*Severity: medium.* Fixed by `core/device.py` (Phase 4).

**F23 — Runtime Python-source code generation for the hot loop.**
`zm_to_cart.py:270-534` writes Python source with tab indentation,
`torch.jit.script` decorators and legacy `# type: (` comments
(`zm_to_cart.py:279`, `:349`, `:410`, `:479`); 8 such comments package-wide
(`intensities.py:43`, `:70`, `:484`; `optim/restraints.py:15`). *Severity:
medium.* Isolated behind two documented functions in Phase 4.

**F24 — `PYTHONHASHSEED` is set too late to matter.** `optim/__init__.py:37` sets
it after interpreter start; the variable is read only at startup. The surrounding
docstring is honest about CUDA non-determinism, which is load-bearing for the
verification strategy (§6.7, C6). *Severity: low.* Fixed in Phase 4.

### I. Performance

**F25 — Repeated work inside tensor preparation.**
- `get_coeffs_dwfactors_occus` re-opens and `json.load`s the scattering-parameter
  file on **every call** (`structure.py:430-437`) — and
  `generate_intensity_calculation_prefix` is called **twice** per tensor build
  (`tensor_prep.py:412-417`), i.e. every GALLOP iteration.
- The intensity prefix is assembled with Python loops: `dw_correction` per
  reflection (`structure.py:542-543`), scattering factors per reflection
  (`structure.py:549-551`), then a double loop over `(reflection, atom)`
  (`structure.py:565-574`).
*Severity: medium-high.* Fixed in Phase 9. **Vectorising changes float summation
order**; validated against the tolerance baseline, not by eye.

### J. Packaging, tooling and documentation

**F26 — Version drift.** `pyproject.toml:8` = `0.1.13`; `gallop/__init__.py:11` =
`0.1.3`. *Severity: medium.* Fixed in Phase 0b.

**F27 — Undeclared direct dependencies; no optional extras.** `matplotlib`
(`optim/local.py:11`), `pandas` (`gallop_streamlit.py:14`,
`streamlit_utils/__init__.py:16`), `monty` (`files/__init__.py:15`) are imported
but absent from `[project.dependencies]`. No way to install without the UI stack.
*Severity: medium-high.* Fixed in Phase 8, sequenced with lazy imports.

**F28 — No static-analysis or CI configuration.** No `ruff`, `mypy`, `isort`,
`pre-commit` or `pytest` config; no `.github/`; no `py.typed`; no `__all__`; zero
type annotations in signatures. *Severity: high as a lever.* Fixed in Phase 0b.

**F29 — Documentation drift.** `swarm.py:32` says `n_swarms` "Defaults to 20" but
the default is `10` (`swarm.py:19`); `local.py:216-217` documents `plot` as
"Defaults to True" while the signature is `plot=False` (`local.py:197`);
`local.py:213-215` documents `multiplication_factor` as "Defaults to 1" while the
default is `0.75`; `README.md:340` refers to `run-gallop.py` (the file is
`run-gallop.bat`); `run-gallop.bat` tells users to run `setup.bat` (the file is
`installer.bat`); `add_data`'s docstring omits SHELX; `structure.py:416-434`
carries `_summary_` placeholders. *Severity: low-medium.*

**F30 — Minor hygiene.** `gallop/README.md` is a 2-line stub; `.gitignore`
duplicated at root and in `gallop/`; `setup.py` is a redundant shim;
`example_data/__init__.py` and `user_settings/__init__.py` are empty, so a missing
data file is caught only by `package-data` globs (`pyproject.toml:37-43`).
*Severity: low.*

### K. Problems found by the audit that revision 1 missed

**F31 — The README's advanced Python example is broken.** `README.md:259` calls
`chi2.calc_chisqd(calculated_intensities, ...)`. No such function exists:
`chi2.py` defines `calc_int_chisqd`, `calc_prof_chisqd`, `get_chi_2` and
`get_chi2_from_CIF`. *Severity: medium.* Repaired in Phase 1 (it is rewritten
there anyway).

**F32 — GSAS `.gpx` input is executed as a pickle.** `files/gsas.py:105` calls
`pickle.load()` on a user-supplied file, so opening an untrusted `.gpx` permits
arbitrary code execution. This is inherent to GSAS-II's own format rather than a
GALLOP defect, but GALLOP exposes it as an input path with no warning.
*Severity: medium (trust boundary).* Documented in Phase 2; the UI must state
plainly that `.gpx` files are executed, not parsed.

**F33 — Space-group intensity coverage is effectively untestable with the
shipped data.** The packaged examples are SG 2 (`example_data/Verap.sdi:7`) and
SG 64 (`example_data/Famotidine.sdi:7`). Of the 22 branches in
`calculate_intensities`, 20 have no reference data. *Severity: high for any
change to `intensities.py`.* Precondition on Phase 7 (§6.7).

---

## 6. Target architecture (v0.2.0)

### 6.1 Principles

1. **Hard break, no shims.** Old paths and signatures are deleted. A migration
   table in the README replaces any compatibility layer.
2. **Type-first.** Full annotations; mypy strict on `core`, `io`, `config`,
   `api`; lenient on `app`. `jaxtyping` + `beartype` on non-JIT tensor
   boundaries, always on.
3. **Pydantic at the edges only** — for data that users type, upload or receive.
   Never in `core`, never in the optimisation loop, never across TorchScript.
4. **One orchestration entry point.** `api.Runner` owns the loop; front-ends
   configure and observe.
5. **Registries over `if/elif`** for input formats and space-group kernels.
6. **Explicit data, no ambient mutation.** Configuration in, results out.

### 6.2 Layout: before → after

```
CURRENT                              TARGET (v0.2.0)
─────────────────────────────────    ─────────────────────────────────────────
gallop/__init__.py                   gallop/__init__.py        (lazy, version)
                                     gallop/py.typed
                                     gallop/config/            ← NEW (pydantic)
                                       settings.py   RunSettings, enums
                                       restraints.py Restraint union
                                       request.py    RunRequest
gallop/structure.py            →     gallop/core/crystal.py    Crystal
gallop/z_matrix.py             →     gallop/core/fragments.py  Fragment (Z-matrix)
gallop/intensities.py          →     gallop/core/intensities.py
gallop/chi2.py                 →     gallop/core/chi2.py
gallop/tensor_prep.py          →     gallop/core/tensors.py    TensorBundle
gallop/zm_to_cart.py           →     gallop/core/geometry.py
gallop/optim/restraints.py     →     gallop/core/restraints.py  (penalty kernels)
                                     gallop/core/scattering.py  ← extracted (F5/F25)
                                     gallop/core/device.py      ← extracted (F22)
gallop/files/dash.py           →     gallop/io/dash.py
gallop/files/gsas.py           →     gallop/io/gsas.py
gallop/files/topas.py          →     gallop/io/topas.py
gallop/files/shelx.py          →     gallop/io/shelx.py
                                     gallop/io/models.py        CrystalData (F19)
                                     gallop/io/registry.py      ← NEW (F19)
gallop/files/__init__.py       →     gallop/report/cif.py       DASHCifWriter
                                     gallop/report/viz.py       py3Dmol (F1/F30)
                                     gallop/report/trajectory.py
gallop/optim/local.py          →     gallop/optim/local.py
gallop/optim/swarm.py          →     gallop/optim/swarm.py
                                     gallop/optim/schedules.py  ← extracted (F13)
                                     gallop/optim/settings.py   Settings (dataclass)
                                     gallop/api/runner.py       ← NEW (F3)
                                     gallop/api/results.py      ← NEW (F11)
gallop/multiGPU.py             →     gallop/api/multigpu.py     (backend of runner)
gallop/gallop_streamlit.py     →     gallop/app/streamlit/main.py
gallop/streamlit_utils/*       →     gallop/app/streamlit/*     (F1/F2)
gallop/cli.py                        gallop/cli.py              (updated path)
```

Renames with real rationale rather than aesthetics:

- **`Structure` → `Crystal`.** The module already creates
  `pmg.core.Structure` (`structure.py`), so the name collides with pymatgen's
  inside the very file that defines it. `Crystal` also says what it is.
- **`z_matrix.Z_matrix` → `core.fragments.Fragment`.** A Z-matrix is one
  representation of a fragment; the object models the fragment.
- **`files/` → `io/` + `report/`**, splitting read, write and visualise (F30).

Deliberately **not** created: a `geometry/` package for a single module (it is a
module, `core/geometry.py`), and any abstraction in `report/` beyond moving
existing code.

### 6.3 The dependency rule, and how it is enforced

"Pydantic at boundaries only" is only real if it is mechanical:

```
app/     → api/, config/, report/, io/
api/     → config/, io/, optim/, core/          (may import pydantic)
config/  → pydantic only                        (no internal deps)
io/      → core/ (target types), pydantic
report/  → core/, io/
optim/   → core/
core/    → numpy, torch                          (NO pydantic, NO UI libs)
```

Enforce with `import-linter` contracts in CI (`forbidden` contract: `core` may
not import `config`, `io`, `app`, `report`, or `pydantic`; `optim` may not import
`pydantic`). This turns the architecture into a test — which is the same
principle being applied to the numerics in Phase 0a.

### 6.4 The pydantic boundary

| Boundary object | Model | Why pydantic |
|---|---|---|
| `RunSettings` | pydantic v2 (`BaseSettings`) | Loaded from `Default.json`, a user file, and widget state. Needs coercion (`"Auto"` → device), `extra="forbid"` so a typo'd key errors instead of being silently ignored, enum membership for `loss`/`schedule`/`optimizer`, and `Field(gt=0)` constraints. A JSON schema falls out for the future front-end. |
| `Restraint` | pydantic discriminated union on `type` | Distance takes 2 atoms, angle/torsion take 4; optional `zm1..zm4`. Replaces ~157 lines of asserts and manual indexing (`structure.py:625-781`). |
| `RunRequest` | pydantic | The programmatic/HTTP entry point. A future custom front-end posts this and gets validation for free. |
| `RunSummary` | pydantic, small scalars only | What the UI, logs and JSON reports need: iteration, best/mean χ², timing, CIF path, MD factor. Heavy arrays stay in `RunResult`. |

**Split `RunSettings` from `UIState`.** Today `user_settings/Default.json` mixes
scientific parameters (`loss`, `n_GALLOP_iters`) with widget state (`memory_opt`,
`animate_structure`, `device="Auto"`). With `extra="forbid"` that mixture breaks
immediately — and separating them is exactly the fix for F2 (the UI making core
decisions). `RunSettings` is the scientific input; `UIState` is the app's
business and never crosses into `optim`.

**Conversion at the line.** Because `optim` may not import pydantic,
`api` converts `config.RunSettings` → `optim.settings.Settings` (a frozen
dataclass). This is one explicit mapping function, and it is the price of keeping
validation out of the numerics. The benefit: `optim` and `core` can be imported,
constructed and tested with no validation dependency at all.

**One documented deviation: `ParsedData`/`CrystalData` is a dataclass, not
pydantic.** Parser output involves no coercion, no enums and no unions — the
three things pydantic is actually for. Because `core` cannot import pydantic, a
pydantic version would additionally require a converted core-side type, so you
would maintain schema + dataclass + converter to obtain validation that a
`__post_init__` provides in ten lines. Recommended shape:

```python
# gallop/io/models.py
@dataclass(frozen=True, slots=True)
class CrystalData:
    hkl: NDArray[np.int64]              # (n_refl, 3)
    intensities: NDArray[np.float64]    # (n_refl,)
    inverse_covariance_matrix: NDArray[np.float64]   # (n_refl, n_refl)
    lattice: Lattice
    space_group: SpaceGroup
    sg_number: int
    source: DataSource                  # StrEnum
    wavelength: float | None = None
    twotheta: NDArray[np.float64] | None = None   # DASH/TOPAS
    dspacing: NDArray[np.float64] | None = None   # GSAS
    sigma: NDArray[np.float64] | None = None
    profile: NDArray[np.float64] | None = None
    baseline_peaks: NDArray[np.float64] | None = None
    n_contributing_peaks: NDArray[np.float64] | None = None
    pawley_chi_sq: float | None = None

    def __post_init__(self) -> None:
        # lengths agree, exactly one of twotheta/dspacing, matrix square and
        # symmetric in shape, hkl is (n, 3), dtypes as declared
        ...
```

This is flagged as **reversible**: say the word and it becomes a pydantic model
with the same field list. It is called out here rather than decided silently.

### 6.5 Typing strategy

**Ratchet, not a phase.** Each migration phase must leave its modules fully
annotated and mypy-strict-clean before the next begins. Otherwise every module
gets rewritten twice. CI enforces the ratchet per-module from Phase 0b.

**Unit types.** `NewType` markers for the quantities whose confusion is a live
bug class in this codebase — Z-matrix angles in degrees, internals in radians,
2θ in degrees, d-spacing in Å:

```python
Degrees = NewType("Degrees", float)
Radians = NewType("Radians", float)
TwoTheta = NewType("TwoTheta", float)
DSpacing = NewType("DSpacing", float)
Angstrom = NewType("Angstrom", float)
```

Concrete sites: `z_matrix.zm_angles_to_radians` (`z_matrix.py:361`, the
degrees→radians conversion), `Crystal.get_resolution(twotheta)`
(`structure.py:225`), and `add_restraint`, whose `value` is degrees for
angle/torsion and Å for distance. Honest limitation: `NewType` is statically
checked only — it does nothing for a mislabelled numpy array, so it applies at
scalar boundaries, which is where these bugs actually occur.

**Tensor shapes.** `jaxtyping` + `beartype` on the **non-JIT** wrapper functions
in `core/tensors.py`, `core/geometry.py`, `core/intensities.py`, `core/chi2.py`:

```python
@jaxtyped(typechecker=beartype)
def get_asymmetric_coords(
    bundle: TensorBundle,
) -> Float[Tensor, "n_samples n_atoms 3"]: ...
```

Checks are O(1) shape/dtype tuple comparisons, not elementwise, so the cost in
the optimiser loop is bounded — but Phase 9 should confirm this by measurement
rather than assumption.

### 6.6 The TorchScript edge

C2 is the constraint that survives the hard break, and it shapes the tensor
design. The resolution is a boundary split:

- **Outside the JIT boundary**: a typed `TensorBundle` dataclass. Human-facing,
  documented, jaxtyping-annotated, mypy-strict.
- **Inside the JIT boundary**: explicit positional tensor arguments, unchanged
  from today. `get_asymmetric_coords(bundle)` becomes an annotated Python wrapper
  that unpacks the bundle into the existing JIT-compiled kernel.

Bundle for humans, positional args for the compiler. Note the practical
consequence: **TorchScript parses annotations itself and will not understand
`Float[Tensor, "..."]`**, so annotated and JIT-compiled functions must stay
separate by construction. This should be confirmed empirically at the start of
Phase 4 rather than assumed.

`get_asymmetric_coords` can therefore stop being `**`-unpacked (C1 dissolves,
since call sites are free to change), while `calculate_intensities` keeps its
current signature shape.

### 6.7 Constraints that survive the hard break

| ID | Constraint | Consequence |
|---|---|---|
| **C2** | TorchScript will not accept mixed-type dataclasses, and parses annotations itself | §6.6 boundary split; JIT kernels keep positional tensor args |
| **C3** | A Python registry cannot be called from inside a `@torch.jit.script` function | Phase 7 moves *dispatch* outside the JIT boundary; each kernel stays JIT-compiled |
| **C5** | `mp.set_start_method('spawn')` (`gallop_streamlit.py:137-141`) | Callbacks crossing to workers must be picklable module-level functions. **Pydantic models and dataclasses are picklable**, so `RunSettings` can cross the boundary as one validated object — a simplification over today's hand-built dict — but closures still cannot |
| **C6** | CUDA is non-deterministic for some ops (`optim/__init__.py:20-27`); default `dtype=torch.float32` | Verification is tolerance-based, never bitwise. "CPU and GPU produce identical results" is not achievable and must not appear in any acceptance criterion |
| **F33** | 20 of 22 space-group branches have no reference data | Phase 7 has a hard precondition; it is not safe to touch `intensities.py` before it is met |

---

## 7. Conventions

**Typing**
- `from __future__ import annotations` everywhere; full annotations on all public
  and internal signatures; `__all__` in public modules; ship `py.typed`.
- mypy strict on `core`, `io`, `config`, `api`, `optim`; lenient on `app`;
  ratcheted per module.
- `jaxtyping` + `beartype` on non-JIT tensor boundaries, always enabled.
- `NewType` for unit-bearing scalars.
- `StrEnum` for `DataSource`, `Loss`, `Schedule`, `Optimizer`, `Radiation`
  (replacing `.lower()` string comparisons).
- `Protocol` for the parser contract and reporter callbacks.

**Data modelling**
- Pydantic v2 (`pydantic-settings` for `RunSettings`) for boundary data only.
- Frozen `slots=True` dataclasses for everything internal.
- `extra="forbid"` on all boundary models; strict numerics, explicit validators
  where coercion is intended.

**Errors, logging, IO**
- Specific exceptions (`UnknownSourceError`, `SGNotSupportedError`,
  `FragmentGeometryError`) instead of `assert`, `exit()` or `print`.
- `logging.getLogger(__name__)` with a `reporter` callback for UI progress;
  no `print` in library code.
- `pathlib.Path` throughout; explicit output directory, never `os.getcwd()`.
- `importlib.resources.files()` for packaged data.
- Document the `.gpx` pickle trust boundary (F32).

**Numerics**
- `torch.pi`/`math.pi` rather than literals (`intensities.py:57`, `:105`).
- Cache static tables (`lru_cache` or module-level load).
- Any change that reorders floating-point operations must be validated against
  the tolerance baseline.

**Tooling**
- `ruff` (lint + format + isort), `mypy`, `import-linter`, `pre-commit`.
- CI: lint → types → import contracts → `import gallop` → example-data χ²
  against the baseline within tolerance.
- Version single-sourced; `CHANGELOG.md`; migration table in the README.
- `[project.optional-dependencies] ui` introduced **with** lazy imports, not
  before.

---

## 8. Migration plan

Ordered so the risky semantics land on top of a working safety net and a settled
layout. Typing is a ratchet applied within every phase, not a phase of its own.

### Phase 0a — Numerical baseline (before any change)

- Capture golden fixtures as **data, not code** — JSON/NPZ that survive the
  rename: per-iteration χ², final intensities, gradient norms, best
  external/internal arrays and CIF coordinates, for both packaged examples
  (SG 2 Verap, SG 64 Famotidine) at a fixed CPU seed.
- **Define the tolerance** (rtol/atol for float32 χ² and intensities). Without
  this, later verification steps are either vacuous or false-fail (C6).
- Record what is verifiable and what is not (F33).
- *Deliverable:* `tests/fixtures/*.npz` plus a thin comparison harness.
- *Risk:* none. Everything else depends on it.

### Phase 0b — Guardrails

- `ruff`/`ruff-format`, mypy (lenient, then ratcheted), `py.typed`, pre-commit,
  `import-linter` contracts (§6.3).
- CI: lint, types, import contracts, `import gallop`, baseline χ² comparison.
- Single-source the version (F26); fix the drifted docstrings (F29); declare the
  missing dependencies **as core deps** (the `ui` extra comes in Phase 8).
- *Risk:* very low.

### Phase 1 — Layout rename (one isolated mechanical commit)

- Move to the §6.2 layout; rename `Structure` → `Crystal`, `Z_matrix` →
  `Fragment`. **Moves and renames only** — no signature changes, no type changes,
  no behaviour changes. Dead code deletion happens here too (F9's shadowed
  copies, F10's identical branch).
- Rewrite the README (including the broken example, F31), the notebooks and the
  `gallop-ui` entry point.
- *Verification:* baseline fixtures reproduce within tolerance; `import gallop`;
  `gallop-ui` launches; the README example runs.
- *Risk:* mechanical but wide (~24 import sites, all user-facing names). The
  isolation of this commit is the mitigation, and the fixtures catch anything
  that is not purely mechanical.
- *Why first:* with no shims, every later change would otherwise be written in
  the old layout and moved again.

### Phase 2 — Pydantic boundary and the parser registry

- `config/`: `RunSettings` (pydantic), enums, `Restraint` discriminated union,
  `RunRequest`, `UIState`. Delete `get_minimiser_settings` and the settings dict.
- `api/results.py`: `RunResult` dataclass (heavy, exact legacy key mapping
  documented) + `RunSummary` pydantic (small scalars).
- `io/`: `CrystalData` + `Parser` protocol + registry; `add_data` raises
  `UnknownSourceError`; document the `.gpx` pickle boundary (F32).
- Replace `exit()` (F15) and the validation `assert`s (F14) with exceptions —
  mostly subsumed by pydantic.
- *Verification:* fixtures; settings JSON round-trip is identity; an invalid
  settings file produces a clear error rather than a crash; invalid restraint
  specs are rejected with field-level messages.
- *Risk:* medium — the settings change touches every consumer at once, which is
  exactly why it is a single deliberate step rather than a shimmed transition.

### Phase 3 — Orchestration seam

- `api/runner.py`: `Runner` owning the loop from `gallop_streamlit.py:122-244`,
  including randomise-worst and shadowing-toggle as explicit options.
- `api/multigpu.py` becomes an execution backend; result merging moves into
  `RunResult` (F11).
- Decompose `minimise`: extract `optim/schedules.py`, the forward pass and the
  post-processing (F13); de-duplicate the four intensity→χ² pairs (F10).
- Callbacks must be picklable module-level functions (C5).
- *Verification:* baseline within tolerance; multi-GPU run produces the same
  shapes, keys and ordering and agrees with the CPU run within tolerance; the UI
  behaves identically. **No acceptance criterion may assert bitwise identity
  across devices** (C6).
- *Risk:* medium.

### Phase 4 — Internal data model, device policy, JIT edge

- `core/tensors.py`: `TensorBundle`; §6.6 boundary split; confirm the
  jaxtyping/TorchScript separation empirically before committing to it.
- `core/device.py`: `resolve_device()`; remove the 8 ad-hoc constructions (F22).
- `core/geometry.py`: one copy of the codegen; two documented entry points
  (F9/F23). Fix the `PYTHONHASHSEED` no-op (F24).
- *Verification:* fixtures; gradient norms within tolerance; generated
  `unrolled.py` byte-identical for the example fragments.
- *Risk:* medium-high — this is the hot path, and both C2 and the JIT boundary
  live here.

### Phase 5 — Enforce typing in CI

- Close the ratchet: every module in `core`/`io`/`config`/`api`/`optim`
  annotated and mypy-strict-clean; jaxtyping applied across the non-JIT tensor
  boundaries; unit types threaded through the scalar interfaces.
- CI flips mypy from ratchet-allowed to blocking for the core packages.
- *Risk:* low **if** the ratchet was honoured per-phase; high if it was deferred
  to here.

### Phase 6 — Decompose `Crystal`, remove hidden state

- Split the 47-attribute object into `Crystal` plus explicit collaborators
  (`scattering.py` extracted); stop `minimise` mutating the crystal (F6); stop
  `tensors.py` writing index attributes back (`tensor_prep.py:180-183`).
- Version any remaining persistence (F18); rename `cif_dwfactors` →
  `CIF_dw_factors` (F7, cosmetic).
- *Verification:* fixtures, including the CIF path; the JSON round-trip used by
  multiprocessing.
- *Risk:* high — the largest surface area. Now safer than it was in revision 2
  because the boundaries are typed and the baseline exists.

### Phase 7 — Space-group kernels (coverage precondition)

- **Precondition (F33):** reference intensities for all 22 branches. Only 2 have
  packaged data. Either generate synthetic structures per branch, or capture
  reference values from the current implementation *before* refactoring it.
- Honour C3: dispatch moves outside the JIT boundary; each kernel stays
  JIT-compiled and keeps its derivation comments.
- *Verification:* per-branch χ² equivalence within tolerance across all 22.
- *Risk:* highest in the plan. Without the precondition this is a blind edit of
  the most numerically sensitive function in the package.

### Phase 8 — Lazy imports, packaging, app extraction

- Make core imports lazy **and** introduce the `ui` extra in the same phase
  (F4/F27 — the ordering matters, or `import gallop` fails without the extra).
- Move the Streamlit code into `app/streamlit/`; update `cli.py:9`; update
  `installer.bat`/`run-gallop.bat`; replace the `pkill` reset with session state
  (F17).
- Document `api.Runner` as the supported programmatic entry point.
- *Verification:* install without the extra on a CPU-only machine and run the
  Python API; then install with it and run the app.
- *Risk:* low.

### Phase 9 — Performance

- Cache the scattering tables; vectorise the intensity prefix (F25).
- *Verification:* a profile **and** χ² equivalence within tolerance — the
  summation order changes.
- *Risk:* low-medium.

---

## 9. Quick wins (superseded by the phases above, but worth doing early)

1. Phase 0a — the baseline and tolerance. Nothing else is safe without it.
2. Rewrite the README example (F31) — currently user-facing breakage.
3. Fix the version drift (F26) and the `.gpx` trust-boundary documentation (F32).
4. Fix the drifted docstring defaults (F29).
5. Fix `PYTHONHASHSEED` (F24) — one line.

---

## 10. Cost, non-goals and risks

**Cost, stated honestly.** A hard break is not free. The rename touches roughly
24 internal import sites across 15 modules plus every user-facing name; every
settings consumer changes at once in Phase 2; the four parsers, the README, the
Colab/Kaggle notebooks and the blog examples all need updating. This is a
multi-week effort for a solo maintainer, and Phases 4, 6 and 7 each carry
genuine numerical regression risk that only the Phase 0a fixtures mitigate.

**Why it is still the right call.** The alternative — additive typing with
permanent shims — pays a smaller cost every month forever, and it does not
actually deliver the typed architecture, because the old dict-shaped call
patterns survive. A single break costs more once and leaves nothing behind.

**Non-goals.**
- No algorithmic change. Every phase is verified by tolerance equivalence against
  the Phase 0a baseline.
- No pydantic in `core`, `optim`, the optimisation loop, or across TorchScript.
- No jaxtyping annotations on `@torch.jit.script` functions.
- No compatibility layer, no `gallop.legacy`.
- No abstraction in `report/` beyond moving existing code; no `geometry/`
  package for a single module.
- No TPU work — it is only anticipated, in that a single device policy and a
  single orchestration entry point localise it.

**Highest-risk assumptions.**
1. That the rename can be made purely mechanical. If Phase 1 turns out to change
   behaviour (e.g. import side effects, `__module__`-dependent paths), the
   isolation argument fails and the phase needs splitting.
2. That TorchScript tolerates the §6.6 boundary split. To be confirmed at the
   start of Phase 4, not assumed.
3. That jaxtyping/beartype overhead is acceptable in the optimiser loop. Bounded
   in principle (O(1) shape checks); must be measured in Phase 9.
4. That `extra="forbid"` on `RunSettings` does not break saved settings files
   containing UI-only keys — mitigated by the `RunSettings`/`UIState` split, but
   it means old settings files will need updating.
5. That the packaged examples are sufficient to catch a regression. They are not,
   for 20 of 22 space-group branches (F33).

---

## Appendix A — Module inventory by role (pre-rename)

| Role | Modules | Notes |
|---|---|---|
| Domain model | `structure.py`, `z_matrix.py` | God object + eager-constructing value object |
| Data input | `files/{dash,gsas,topas,shelx}.py` | Ad-hoc dict contracts; GSAS pickles input |
| Data output | `files/__init__.py` (writer half) | Mixed with py3Dmol visualisation |
| Math/GPU kernels | `intensities.py`, `chi2.py`, `zm_to_cart.py`, `optim/restraints.py` | JIT-scripted; constrain any container refactor |
| Tensor plumbing | `tensor_prep.py` | Nested dicts, `**`-unpacked at call sites |
| Optimisation | `optim/{local,swarm,restraints}.py` | 511-line `minimise`, 39 parameters |
| Execution backends | `multiGPU.py` | Duplicates result assembly |
| Orchestration | *(none — in `gallop_streamlit.py`)* | **The main gap** |
| UI | `gallop_streamlit.py`, `streamlit_utils/*` | Holds core configuration policy |
| Distribution | `cli.py`, `pyproject.toml`, `installer.bat`, `run-gallop.bat` | Version drift; installer ignores extras |

## Appendix B — Evidence index

All paths are pre-rename (§2). References were re-verified during the audit, and
the audit's corrections were independently re-verified before being applied.

| Finding | Key locations |
|---|---|
| F1 | `gallop/structure.py`, `gallop/streamlit_utils/structure.py` |
| F2 | `streamlit_utils/structure.py:69-161` |
| F3 | `gallop_streamlit.py:122-244`, `multiGPU.py:57-164`, `README.md` |
| F4 | `gallop/__init__.py:1-9`, `optim/local.py:11`, `files/__init__.py:20` |
| F5 | `structure.py:73-146`, `:201-210`, `:261`, `:272`, `:279`, `:284` |
| F6 | `local.py:737-738`, `:752`, `tensor_prep.py:180-183`, `multiGPU.py:35-37` |
| F7 | `structure.py:129`, `:163`, `:477`, `files/__init__.py:60-65`, `tensor_prep.py:382` |
| F8 | `structure.py:240-255`, `:287-291` |
| F9 | `zm_to_cart.py:270`, `:311`, `:400`, `:441` |
| F10 | `local.py:535-542`, `:627-635` |
| F11 | `multiGPU.py:120-160`, `files/__init__.py:266-279`, `:318-330` |
| F12 | `local.py:24-66`, `streamlit_utils/structure.py:69-161`, `streamlit_utils/settings.py:123-355`, `user_settings/Default.json` |
| F13 | `local.py:309-819`, `intensities.py:67-482`, `streamlit_utils/settings.py:123-355`, `structure.py:625-781`, `tensor_prep.py:12-221`, `files/__init__.py:88-225` |
| F14 | 13 asserts: `tensor_prep.py:254,332,372,465`; `structure.py:682,683,685,703,715,724,738`; `optim/swarm.py:119`; `streamlit_utils/structure.py:28` |
| F15 | `local.py:298`, `:554`, `:560`, `swarm.py:493` |
| F16 | 55 live `print(` calls (58 incl. `files/topas.py:116-118`) |
| F17 | `streamlit_utils/__init__.py:72-96`, `streamlit_utils/files.py:217`, `gallop_streamlit.py:116`, `files/dash.py:207-216` |
| F18 | `structure.py:150-211`, `z_matrix.py:102-136` |
| F19 | `structure.py:248-291`, `files/dash.py:38-57`, `files/gsas.py:64-73`, `tensor_prep.py` (twotheta fallback) |
| F20 | `intensities.py:66-70`, `:107-438`, `:~470-478` |
| F21 | `tensor_prep.py:12-221`, `:428-430`, `chi2.py:97`, `zm_to_cart.py:150-163` |
| F22 | `multiGPU.py:45`, `local.py:474,745,750`, `tensor_prep.py:338`, `streamlit_utils/structure.py:87,91,94` |
| F23 | `zm_to_cart.py:270-534`, `:279`, `:349`, `:410`, `:479`; `intensities.py:43,70,484`; `optim/restraints.py:15` |
| F24 | `optim/__init__.py:20-27`, `:37` |
| F25 | `structure.py:430-437`, `:542-574`, `tensor_prep.py:412-417` |
| F26 | `pyproject.toml:8`, `gallop/__init__.py:11` |
| F27 | `optim/local.py:11`, `gallop_streamlit.py:14`, `streamlit_utils/__init__.py:16`, `files/__init__.py:15`, `pyproject.toml:17-28` |
| F28 | absence of `[tool.ruff]`/`[tool.mypy]`/`.github/`/`py.typed`/`__all__` |
| F29 | `swarm.py:19` vs `:32`, `local.py:197` vs `:213-217`, `README.md:340`, `run-gallop.bat`, `structure.py:416-434` |
| F30 | `gallop/README.md`, duplicated `.gitignore`, `setup.py`, `pyproject.toml:37-43` |
| F31 | `README.md:259`; `chi2.py` exports |
| F32 | `files/gsas.py:105` |
| F33 | `example_data/Verap.sdi:7` (SG 2), `example_data/Famotidine.sdi:7` (SG 64) |
| C2 | `intensities.py:66-70`, `zm_to_cart.py:12`, `optim/restraints.py:10-15` |
| C3 | `intensities.py:107-438` inside `@torch.jit.script` |
| C5 | `gallop_streamlit.py:137-141`, `multiGPU.py:35-45` |
| C6 | `optim/__init__.py:20-27`, `local.py:310` |

## Appendix C — Revision history

**Revision 3 (this document)** — strategy change. The maintainer dropped the
compatibility constraint in favour of a v0.2.0 hard break, which dissolved two of
the six audit constraints and changed the plan's entire shape.

| Change | From (revision 2) | To (revision 3) |
|---|---|---|
| API strategy | additive, no break | single hard break, no shims |
| Layout | `api/` + two file moves only; wholesale rename withdrawn | full rename, performed **first** as one isolated commit |
| Rename order | last (after semantics) | first (immediately after baseline) |
| Validation | none proposed | pydantic at boundaries, enforced by `import-linter` |
| Typing | annotations only | mypy strict + jaxtyping/beartype + unit `NewType`s |
| `TensorBundle` | deferred, "may not be expressible" | adopted, with a JIT-edge boundary split (§6.6) |
| `RunSettings` obstacle (C4) | blocked by `find_learning_rate`'s `.copy()` | dissolved — the function is rewritten |
| C1 (`**`-unpacking) | blocking constraint | dissolved — call sites are free to change |
| Shim-removal phase | Phase 10 (added) | removed — there are no shims |
| Effort framing | low-risk incremental | multi-week rewrite, risks stated in §10 |

**Revisions 1 → 2** — audit corrections. For the record, revision 1 asserted 25
things that were wrong or overstated; the material ones were: F7 was reported as
a data-loss bug when it is a naming inconsistency; `TensorBundle` was called
"low risk"; and Phase 3's acceptance criterion ("CPU and multi-GPU identical for
the same seed") contradicted F24 in the same document. The full correction list
is in the audit rather than reproduced here.