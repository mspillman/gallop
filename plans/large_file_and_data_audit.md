# Large-file and embedded-pure-data audit (B12)

Audit date: 2026-12-18. Baseline: `refactor` at `25fa656` (post-B11 packages,
B10 terminology, B3/B7/B8 and review-note backlog).

**Implementation status:** maintainer approved the full plan; implementation
landed in `1600545` (data assets + mappings), `3aca859` (Triton kernel splits),
and the cohesive package/helper splits in the following hardening commit.
The proposals below are retained as the audit record. `io/cif.py` and
test/tool file splits were intentionally left as accepted cohesive modules.

## Scope and method

- Package Python files under `src/gallop/` (all modules; line counts from
  `wc -l`; responsibilities from AST top-level/class-method spans and manual
  reading).
- Repository-owned data assets and non-Python package files (`find
  src/gallop -type f ! -name '*.py'`).
- AST scan for module-level/large dictionary/list/tuple/set literals, long
  string constants (excluding ordinary docstrings where noted), and manual
  review of modules with the largest literals.
- Test and tool files were counted for context but are not release-package
  modules; splitting them is optional and lower priority.

## 1. Large-file inventory (`src/gallop`, 22,141 lines total)

Thresholds used: **high** = >=700 lines or a file mixing distinct layers;
**medium** = 500-699 lines; **low** = below 500 with only a local concern.

| Priority | File | Lines | Responsibilities today | Proposed breakdown (for approval) |
|---|---:|---|---|---|
| High | `core/backends/zmchain_triton.py` | 1332 | Triton forward/backward kernels for rigid and flexible ZM chains, fragment topology cache/validation, `_FusedChain` autograd, public fallback/dispatch | Split kernel definitions (`zm_forward_kernel`, `zm_backward_kernel`, `rigid_forward_kernel`, `rigid_backward_kernel`, device helpers) into `core/backends/zmchain_triton_kernels.py`; keep host cache, `_FusedChain`, and `get_asymmetric_coords` in `zmchain_triton.py`. Update `.importlinter` Triton-import allowlist to admit the kernel module; update tests/tools importing kernel symbols. |
| High | `core/chisqd_inputs.py` | 1189 | Typed records (`Layout`, `ZmTensors`, `ReflectionTensors`, `ChisqdInputs`), normalisation/validation, fragment tensor build, reflection/symmetry tensors, raw-% initialisation, build orchestration, restraint inputs, profile tensors | Convert to package `core/chisqd_inputs/` with `models.py`, `normalise.py`, `zm.py`, `reflections.py`, `restraints.py`, `profile.py`, `builder.py`, and interface-only `__init__.py` re-exporting the current public names so `gallop.core.chisqd_inputs` remains the stable public path. Update internal imports/tests; keep `ChisqdInputs` and all current function signatures unchanged. |
| High | `core/backends/restraints_triton.py` | 1152 | 260-line forward + 514-line backward Triton kernels, autograd wrapper, static input validation/contiguity, public dispatch | Split kernel definitions into `core/backends/restraints_triton_kernels.py`; keep `_RestraintPenaltyTriton`, validation and `calculate_restraint_penalties` in `restraints_triton.py`. Update kernel-source provenance path, baseline `source_sha256`, and import contract; run CUDA/Triton and profile gates. |
| High | `app/streamlit/settings.py` | 952 | Platform settings directory/load/save, option/clamp helpers, three large UI forms (`general_settings`, `local_settings` 452 lines, `pso_settings` 219 lines), `get_all_settings` | Convert to package `app/streamlit/settings/` with `storage.py` (paths/load/save), `widgets.py` (`get_options`, clamp helpers, constants), `general.py`, `local.py`, `pso.py`, and interface-only `__init__.py` re-exporting the current public names used by the app/tests. Preserve widget keys/labels/defaults and validation behaviour. |
| High | `core/space_group.py` | 916 | `ResolvedSpaceGroup` model/serialisation, symmetry-operation parsing/validation/formatting, Hall/spglib candidate lookup, setting resolution, CIF metadata parsing | Convert to package `core/space_group/` with `model.py` (record + serialisation), `operations.py` (operation algebra/validation), `hall.py` (spglib database/candidate matching), `resolve.py` (`resolve_space_group`, CIF metadata), and interface-only `__init__.py`. Existing exhaustive Hall/IT tests and 530-setting coverage remain the safety net. |
| High | `core/backends/intensities_triton.py` | 716 | Fused cos/sin kernel, fallback forward/backward kernels, static cache/coset analysis, fallback autograd, public dispatch | Split Triton kernel definitions into `core/backends/intensities_triton_kernels.py`; keep static cache, coset analysis (`_coset_halving`), `_FusedFallback`, and dispatch in `intensities_triton.py`. Update import contract/tests/tools referencing private symbols. |
| Medium | `api/runner.py` | 672 | Reporter/progress records, device helpers, `Runner` (535 lines: settings resolution, metadata refresh, learning-rate search, iteration loop, multi-GPU, result/callback handling) | Keep public `Runner` facade; split reporter/progress/error helpers into `api/runner_models.py` and device/back-end probes into `api/runner_devices.py`; optionally extract metadata/learning-rate/iteration stages into `api/runner_stages.py` only if the class remains hard to read. Update monkeypatch targets in tests/tools. |
| Medium | `core/crystal.py` | 661 | Crystal state/loading/affines/DOF plus ~200 lines of restraint selector/spec validation and resolution helpers | Extract restraint validation/index resolution helpers into `core/restraint_selectors.py`; keep `Crystal` and `add_restraint` public method unchanged. Low-risk local move; update internal tests as needed. |
| Medium | `io/cif.py` | 558 | Typed CIF read/parse/space-group conversion and typed CIF rendering/writing in one module | Optional split into `io/cif_reader.py` and `io/cif_serialization.py` behind the existing `gallop.io.cif` public module (module re-exports). Low urgency; file is cohesive and only modestly over threshold. |
| Low | `core/scattering.py` | 495 | Prefix/scattering calculations plus 118-entry `atomic_numbers` literal | No file split needed; move `atomic_numbers` to data assets (section 2), bringing module below 400 lines. |
| Low | `app/streamlit/files.py` | 393 | Upload/file-selection UI plus 52-entry `_FIELD_SECTIONS` mapping | No file split needed; derive `_FIELD_SECTIONS` from `RunSettings` section models (section 2). |
| Low | `optim/local/entrypoints.py` | 397 | `find_learning_rate` (108 lines) and `minimise` (253 lines, including a ~10.7k-character docstring) | Optional readability pass: trim the oversized `minimise` docstring and rely on README/API references; do not split numerical stages further without need. |

Not recommended for splitting: `io/models.py` (validated data records),
`core/restraints.py` (typed inputs + eager/fused dispatch), `core/space_group`
subfunctions are already cohesive inside the proposed package, and the
remaining 300-470-line modules.

### Secondary: tests and tools (not package modules)

Largest files are `tests/core/test_backends.py` (1837), `tests/api/test_runner.py`
(1503), `tests/optim/test_local.py` (1273), `tests/core/test_restraints.py`
(1232), `tests/tools/profile_restraints.py` (1132), `tests/app/test_ui_settings.py`
(1001), and `tests/optim/test_swarm.py` (871). These are broad test suites by
design; recommend leaving them unless a concrete review pain point appears.
`tests/tools/profile_restraints.py` is the only tool over 700 lines and could
later split workload construction from measurement/reporting, but it is not
shipped in the wheel.

## 2. Embedded pure-data inventory

| Priority | Location | Data today | Proposed action |
|---|---|---|---|
| High | `core/scattering.py:34` | `atomic_numbers` dictionary of 118 element symbols embedded in Python | Move to `src/gallop/data/atomic_numbers.json` (or an equivalent validated data table) and load through the shared data loader; keep the same lookup behaviour and error messages. |
| High | `src/gallop/atomic_scattering_params.json` and `src/gallop/neutron_scattering_length.json` | Repository-owned scattering data files at package root | Collect into a coherent `src/gallop/data/` package alongside `atomic_numbers.json`. Load with `importlib.resources.files("gallop.data")` and validate table shape/types on load. Remove old package-root paths (clean break, no duplicate copies), update packaging/MANIFEST/CI distribution checks and tests. |
| Medium | `app/streamlit/files.py:54` | `_FIELD_SECTIONS` 52-entry mapping from field name to `(section, section_field)` | Derive the mapping from `RunSettings` and its six section models (single source of truth) rather than maintaining a literal list; preserve current field labels/order and test the resulting map equality. |
| Medium | `core/crystal.py:20` and `app/streamlit/structure.py:105` | Duplicated restraint atom/field count maps (`distance` 2/4, `angle` 4/6, `torsion` 4/6) | Centralise the domain counts in `core/restraints.py` (e.g. restrained atom counts) and derive the UI field count as atom count + value/weight fields; keep one source and test both maps. |
| Low | `api/runner.py:40`, `api/metadata.py:48` | Small tolerance/rank mappings (`_TOLERANCES`, `_BACKEND_RANKS`) | Keep as code constants; they are behavioural configuration adjacent to algorithms, not data assets. |
| Low | Package initialiser `__all__`/lazy export tables (`app/streamlit/__init__.py`, `io/__init__.py`, `core/backends/__init__.py`) | Interface metadata | Keep in Python; standing interface-only initialiser rule. |
| Low | `src/gallop/user_settings/Default.json` | Shipped default settings document | Keep under `user_settings/` (configuration asset with load/save semantics, not scientific data); do not mix with scattering data. |
| Low | `src/gallop/example_data/*` | Packaged example structures/profiles | Keep as example data; owned by tests/demo contract. |

No other large pure-data literals were found by the AST scan. Remaining
dictionaries/lists are small parser tag maps, enum/option lists, algorithmic
constants, CLI options, or interface export tables.

## 3. Proposed implementation sequence after approval

1. **Data assets (`src/gallop/data/`):** move/create the three scattering JSON
   assets; add one loader/validation path (no duplicated tables/aliases); update
   package data, MANIFEST, CI distribution checks, tests and docs. Low
   behavioural risk; run CPU/Triton/baseline/packaging gates.
2. **Remove drift-prone mappings:** derive `_FIELD_SECTIONS` and centralise
   restraint atom/field counts; tests pin current values/ordering. Low risk.
3. **Kernel/host splits:** split the three Triton backend modules into kernel
   modules plus host/driver modules, update import-linter Triton allowlist,
   provenance paths and measured baseline metadata, and run the full
   Triton/CUDA + baselines + profile gates. Highest mechanical risk; dedicated
   review.
4. **Cohesive package splits:** `chisqd_inputs`, `space_group`, Streamlit
   settings, then `crystal` restraint selectors and `runner` helpers. Keep all
   current public import paths stable through interface-only package
   `__init__.py` re-exports; update internal imports/tests/tools; preserve
   signatures, defaults, error messages and numerical results. Run static
   gates plus CPU/UI/Triton/slow/baselines after each split.
5. **Do not split** `io/cif.py` or test/tool files unless a later need is
   demonstrated; record them as accepted medium/large cohesive modules.

## 4. Approval needed

- Approve or reject the data-asset collection (`src/gallop/data/` + loader
  move, clean removal of old package-root paths).
- Approve or reject the `_FIELD_SECTIONS` derivation and restraint count
  centralisation.
- Approve or reject the kernel/host splits and the listed cohesive package
  splits, or select a subset/order.
- No splits or data moves will be made until this approval is recorded.
