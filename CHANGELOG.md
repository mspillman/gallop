# Changelog

All notable changes to GALLOP are documented here. The 0.2.0 release is a
hard-break release: old module paths, settings, result objects and parser
adapters are removed rather than aliased. See the migration table in
[README.md](README.md#migration-from-01x-to-020) for old-to-new names.

## [Unreleased]

### Breaking changes

- **Browser UI replaced Streamlit:** the prototype browser interface is now the
  primary UI under `gallop.ui` (backend) and `ui/frontend/` (React/TypeScript
  source), with built assets packaged under `gallop/ui/static/`. The
  `gallop-ui` console entry point now starts `gallop.ui.server`; the
  `gallop.app.streamlit` package, its tests, `UIState`,
  `load_settings_document`, `save_settings_document` and the Streamlit-only
  dependencies are removed. Legacy `run_settings + ui_state` settings documents
  are migrated by the workspace importer.
- **Base dependencies:** the FastAPI/Uvicorn browser backend (`fastapi`,
  `uvicorn`, `python-multipart`) and visualization packages (`matplotlib`,
  `py3dmol`) are part of the base install; only the optional `cuda` extra
  remains. Streamlit, Altair, mpld3 and pandas leave the UI dependency stack.
- **Default settings document:** the packaged `Default.json` stores
  `launch_options` instead of `ui_state`; legacy documents remain importable
  through the browser UI settings importer.
- **Browser UI API contracts:** the unused `queue` preference is removed from
  launch/rerun requests (runs queue automatically when active); `/api/v1/system`
  reports `app.version` (UI version) and `app.gallop_version` (GALLOP version)
  instead of `ui_version`; and `.gpx` trust acknowledgements are content-bound
  tokens (`gsas_pickle:<sha256>`). The browser UI audit fixes also remove the
  unreachable Library route and expose previously hidden expert optimiser
  settings.

### Removed

- **Archived historical probes:** removed the tracked `tests/tools/repro/`
  directory (96 legacy scripts and result JSONs, including the old Langevin/
  reheat experiments and superseded `triton_zm` prototype harnesses). These
  files were unmaintained, excluded from package builds and normal test/lint
  gates, and are superseded by the promoted `tests/tools/` scripts and pytest
  backend/optimiser coverage. Ruff configuration, code-rule audits, test/tool
  documentation and collection comments no longer reference the archive.

### Dependencies and tooling

- Refreshed the Python dependency lock to current releases compatible with
  Python >=3.11: `monty 2026.10.21`, `numpy 2.4.6` (2.6 on Python >=3.12),
  `scipy 1.17.1` (1.18 on Python >=3.12), `pymatgen 2026.10.24`,
  `spglib 2.8.0`, `tqdm 4.70.2`, plus updated development and UI/viz
  dependencies.
- **Flexible GPU dependency ranges:** relaxed `torch` to `torch>=2.6,<3` and
  the `cuda` extra to `triton>=3.2,<4` / `triton-windows>=3.2,<4` so users can
  select older PyTorch/CUDA/Triton stacks for older GPUs and drivers. The
  default resolved stack is now Torch 2.16 / Triton 3.9 / CUDA 13.2, with the
  Windows `uv` wheel source moved from `pytorch-cu118` to `pytorch-cu132`.
  README installation documentation now lists supported profiles for the latest
  stack, CUDA 12.6, the official Turing stack (Torch 2.6 / Triton 3.2, CUDA
  11.8/12.4/12.6) and CPU-only installs, including manual `uv`/`pip` commands
  for overriding the default wheel index.
- Updated the frontend dependency stack to React 19.3, ECharts 6.1, Vite 8,
  Vitest 5, TypeScript 7 and current testing-library/jsdom packages; removed
  the unused `3dmol` npm package (the viewer uses the vendored 3Dmol.js).
- Added separate CI jobs for frontend typecheck/tests/build and the live browser
  UI smoke test, and updated packaging checks for the UI package data and
  `gallop-ui` entry point.

### Added

- **Debye-Waller factor annealing (experimental, off by default):**
  added `calculation.dw_annealing_enabled`, `dw_annealing_schedule`
  (`"linear"` or `"cosine"`), `dw_annealing_start_sigma` (default `0.5` Å,
  ≈ `19.7` Å² additive boost) and `dw_annealing_end_sigma` (default `0.0` Å),
  mirrored in frozen `Settings`, `Default.json`, standard UI controls and schema
  metadata. The user-facing schedule is parameterised by per-axis Gaussian RMS
  positional error σ via `B = 8π²σ²`; the linear/cosine schedule is applied in
  σ space and converted per outer iteration to an additive boost `ΔB(t)` that is
  applied once per independent run by multiplying the existing scattering prefix
  by `exp(-ΔB(t) s²)`; input DW factors stay unchanged and the unboosted prefix
  cache is reused across iterations. The scheduled boost drives only the local
  optimisation objective; the returned per-particle χ² FOM, best H-inclusive
  χ² and profile references are evaluated with the final DW factors
  (`dw_annealing_end_sigma`, zero by default) before hand-off to the swarm, so
  swarm updates compare every particle on a common baseline. Both objective and
  final FOM boosts propagate through the local minimiser, learning-rate search
  and multi-GPU worker configuration, annealing is a no-op when
  `include_dw_factors=False`, and per-iteration result/run metadata and logs
  record `dw_annealing` provenance (including `sigma`, `boost`, `final_sigma`
  and `final_boost`) plus scalar
  `dw_annealing_sigma`/`dw_annealing_final_sigma` and
  `dw_annealing_boost`/`dw_annealing_final_boost`. Disabled/default runs are
  numerically unchanged; learned DW parameters, hydrogen/non-hydrogen split
  schedules, per-atom DW and within-local-optimiser-step annealing remain
  future phases.
- **Particle-count throughput auto-tuning:** default
  `pso.particle_count_mode="auto_throughput"` (Manual remains selectable)
  probes the real local-optimisation path for a single CUDA device, selects on
  per-local-step throughput, keeps particles per swarm (`swarm_size`) fixed,
  selects the number of swarms (`n_swarms`) in whole-swarm multiples, and
  records cache/fallback provenance. It includes robust multi-sample timing,
  memory/time/OOM handling, `auto_max_particles`, `auto_memory_fraction`,
  `auto_probe_seconds`, workspace tuning cache, and a standalone
  `tests/tools/throughput_probe.py`.
- **Triton kernel block auto-tuning:** `backend.triton_block_mode = "auto"`
  and `backend.intensity_triton_blocks = "auto"` are now the defaults and tune
  fused geometry/restraint/ZM and intensity block sizes (fast- and
  accurate-trig paths), with a persistent hardware/runtime/shape-keyed cache,
  tested-default fallback, and `tests/tools/triton_block_bench.py`. Resolved
  intensity blocks flow through the local loop into the fused intensity
  dispatcher; manual sample blocks and tested-default intensity blocks remain
  selectable.
- **Browser UI tuning workflow:** Setup gains an Estimate throughput / Recompute
  panel showing candidate measurements, recommendations and provenance; Review
  and launch show auto-tuning status; Run Monitor and manifests/snapshots record
  the tuning phase, resolved values, cache/fallback provenance and warnings
  through the typed `/tuning/estimate` endpoint and `tuning.resolved` SSE event.

### Changed

- **Particle auto defaults and semantics:** `pso.particle_count_mode` now
  defaults to `"auto_throughput"` in `RunSettings`, frozen `Settings`,
  `Default.json`, schema metadata, tests and docs; Manual remains selectable.
  Automatic resolution optimises strictly per-local-step throughput
  (`candidate_particles / median_step_seconds`), probes a fixed whole-swarm
  grid independent of hidden manual `n_swarms`, and reports effective
  `n_swarms`/`swarm_size`/`total_particles` without requested-versus-selected
  particle fields. `predicted_iteration_seconds` is explicitly labelled as a
  local-optimisation-phase estimate (`n_LO_iters × median_step_seconds`), PSO
  overhead probing is removed from the probe path, and
  `predicted_throughput` equals the selected candidate's per-step
  particles/second. CPU, multi-GPU and unsupported contexts emit a
  non-blocking UI warning and resolve to the configured counts with fallback
  provenance instead of blocking validation/launch/estimate. Particle
  selection is argmax on combined per-local-step throughput across repeated
  alternating-order measurement passes (three passes × fifteen timed steps by
  default, combined per candidate). The particle cache layer payload version
  is bumped to 5, selection constants/algorithm, probe repeats and generator
  versions are included in the key, and schema metadata returns friendly
  `option_labels` with CUDA-kernel wording for tuning enums.
- **Triton auto defaults:** `backend.triton_block_mode` and
  `backend.intensity_triton_blocks` now default to `"auto"` in `RunSettings`,
  the frozen runtime `Settings`, `Default.json` and UI metadata. Manual/default
  overrides remain selectable and unchanged; CPU, reference, no-Triton and
  multi-GPU runs resolve auto modes to tested defaults with fallback
  provenance and warnings.
- **Particle auto swarm-count semantics:** automatic particle population
  tuning keeps particles per swarm (`swarm_size`) fixed and selects the
  resolved number of swarms (`n_swarms`) in whole-swarm multiples. Tuning
  results, run-preflight provenance, caches and settings summaries now report
  only effective `n_swarms`, `swarm_size` and `total_particles` (Manual and
  fallback report the configured counts as effective), without
  requested-versus-selected particle fields. The particle tuning cache
  layer/payload version changed, so old semantically different entries are not
  reused.

- **Ring flexibility in Setup:** Structure & restraints can highlight inferred ring-closing bonds in the 3D
  preview, select one from the ring-bond list, and open the ring via a new
  `POST /api/v1/workspaces/{id}/files/{file_id}/break-ring` endpoint. Opening preserves the original uploaded
  Z-matrix, stores the opened result as a derived draft file (`derived_from` recorded, **Ring opened** badge and
  **Restore original** action via `restore-zmatrix`), preserves atom order/labels/coordinates/connections, marks one
  non-hydrogen ring torsion refinable, increases internal DoF by one, removes the inferred closure from the preview,
  and can optionally append a distance restraint across the opened ring at the selected atoms' current separation.
  Auto-generated ring restraints use exact per-Z-matrix atom indices and filename selectors; uploaded Z-matrices with
  duplicate atom labels are auto-renamed deterministically to unique labels with a visible warning, and ambiguous
  duplicate label selectors are rejected. Atom picking in the viewer is never intercepted by ring-bond selection.
  General bond deletion/topology editing is intentionally out of scope.

### Fixed

- **Particle tuning estimator correctness:** structure fingerprints are now
  content-only and exclude Z-matrix/input filenames and absolute paths, so
  estimates staged in temporary directories reuse cache entries in worker run
  directories; backend metadata in the particle cache key ignores process-local
  disable flags and includes all Triton/backend settings; changing hidden
  `n_swarms` no longer changes candidates, keys or selection; the knife-edge
  single-pair plateau stop is replaced with running-best confirmed plateau
  detection; low-sample/truncated candidates (<3 samples) are rejected; memory
  growth is pre-estimated before oversized allocations; non-OOM probe/runtime
  failures return a clean fallback; and selected count/timing always refer to
  one actual in-bounds candidate. Particle provenance now records stop reason,
  probe elapsed time, sample count/dispersion, and probe versus run CUDA kernel
  block configurations.
- **Chart and structure-viewer continuity:** live chart refreshes preserve
  user x/y dataZoom windows (including exact value ranges) until the user
  clicks Reset zoom; structure viewers preserve rotation/pose/zoom across
  structure updates and view remounts per view key, resetting only on explicit
  Reset view.
- **Browser UI audit hardening:** streaming upload-size enforcement before
  buffering, Host/Origin validation and `nosniff` headers, exception-safe run
  supervision/finalisation, atomic workspace draft/upload index updates,
  restart finalisation for interrupted runs, bounded Compare requests,
  content-bound `.gpx` trust tokens, corrupt-snapshot degradation, CSV quoting,
  disabled-queue cleanup, accessibility/focus fixes, GSAS-II profile loading,
  workspace-switch/save race guards, and refreshed Help/README/UI copy.

## [0.2.0] - 2026-12-17

### Breaking changes

- **Package layout:** the package moved to `src/gallop/` and is split by
  responsibility (`core/`, `io/`, `config/`, `api/`, `optim/`, `report/` and
  `app/streamlit/`), with `optim.local` and `optim.swarm` as packages whose
  initialisers expose the public facades. The old top-level `gallop/*` modules and the
  `gallop.files`/`gallop.streamlit_utils` layout are removed. `import gallop`
  is lazy and works without the optional UI or CUDA stacks.
- **Renamed types and functions:** `Structure` → `Crystal`
  (`gallop.core.crystal`), `Z_matrix` → `Fragment`
  (`gallop.core.fragments`), `CrystalData` → `PxrdData` (`gallop.io.models`),
  `get_asymmetric_coords` → `asymmetric_coords`, and canonical `chisqd`
  spelling throughout (`chi2`/`chi_2` removed; `get_chi_2` → `get_chisqd`,
  `get_chi2_from_cif` → `get_chisqd_from_cif`).
- **Keyword renames:** `DASHCifWriter(significant_figures=...)` becomes
  `DASHCifWriter(decimal_places=...)` (fixed decimal places, default 8), and
  `save_animation_from_trajectory(Crystal=...)` becomes
  `save_animation_from_trajectory(crystal=...)`. The old keywords are removed,
  not aliased.
- **Typed settings and results:** `RunSettings` is composed from six validated
  sections (`run`, `structure`, `calculation`, `optimiser`, `pso`, `backend`)
  and converted once to the frozen `gallop.optim.settings.Settings`; `UIState`
  is separate. `RunRequest` and `RunSummary` are pydantic models and
  `RunResult` is a typed dataclass. Legacy flat settings dictionaries,
  `get_minimiser_settings`, `load_settings_file`/`split_settings_mapping`,
  legacy result key maps and dictionary loaders are removed.
- **Pydantic IO boundary:** PXRD, Z-matrix and CIF records are validated
  pydantic models (`PxrdData`, `ZMatrixData`, `CifData`) parsed through the
  registry (`parse_pxrd_data`). Raw-dictionary parser adapters and legacy
  parser result paths are removed. CIF reading/writing uses gemmi and external
  format output goes through `gallop.io`.
- **Space-group settings and symmetry:** all space groups resolve through the
  setting-aware `ResolvedSpaceGroup`/`resolve_space_group` API using spglib
  Hall metadata, DASH `IT:setting` values, CIF setting/symmetry metadata or
  explicit symmetry operations. Non-standard settings and origin choices are
  preserved through geometry, expansion, CIF/JSON round-trips and intensity
  calculation; origin-choice-1 intensity correction is handled.
- **Generic intensity expansion:** all 22 dedicated ITA intensity branches and
  their branch tables are deleted. Every space group, standard or non-standard,
  uses the generic full-cell symmetry expansion; the compile tier compiles that
  generic body.
- **TorchScript retired:** `torch.jit` usage and the TorchScript compilation
  tier are removed. The numerical path is eager PyTorch, with an optional
  `torch.compile` tier for intensities and optional Triton kernels for capable
  CUDA inputs.
- **Backends and compile policy:** backend selection is explicit through
  `gallop.core.backends.selector` (`Backend`, `auto`/`reference`/`compile`/
  `fused`, capability predicates, hard errors for incapable explicit requests).
  Automatic compilation only selects the compile tier on CUDA; an explicit
  `"compile"` request remains available on CPU. `compile_mode` accepts
  `"default"` and `"reduce-overhead"`. Explicit `"compile"` or `"fused"`
  requests raise `BackendUnavailableError` when the requested tier is
  incapable or disabled. Automatic selection falls back safely on capability
  or runtime failures; a compile-tier construction, trace or warm failure
  disables compilation for the process and falls back to the eager reference
  with a warning even under an explicit `"compile"` request, while runtime
  failures under an explicit `"fused"` request are re-raised.
- **Restraints:** restraints are compiled once per run into the frozen
  `RestraintInputs` container (`gallop.core.restraints`) with hydrogen-filtered
  and full index tables, an empty-restraint fast path, and atomic
  index/device/dtype validation. A fused Triton restraint penalty forward and
  backward is available on capable CUDA inputs after a measured threshold
  gate; the eager reference remains the oracle and fallback.
- **Launcher and UI:** the Streamlit app lives under `gallop.app.streamlit`,
  with helpers in named modules. `gallop.cli` is replaced by
  `gallop.app.streamlit.launcher` and the `gallop-ui` console entry point. UI
  state is separated from scientific settings, reset is session-state based,
  and the UI stack is optional under the `ui` extra. Core-only installs do not
  require Streamlit or Triton.
- **License:** MIT License replaces GPL-3.0; the only copyright line is in
  `LICENSE`.
- **Terminology:** the provisional “bundle” wording is removed from code,
  docstrings, tests, tools and documentation in favour of input-container
  wording; the public typed contracts remain `ChisqdInputs`/`RestraintInputs`.

### Performance and numerical improvements

- **Scattering:** cached scattering-factor tables and a vectorised
  intensity-prefix build with summation-order validation.
- **Intensity evaluation:** fused Triton kernels for the generic symmetry
  expansion with cosine/sine coset halving and fast-trig block sizes; the
  generic `torch.compile` body is available for CUDA and long CPU runs.
- **Geometry:** fused Triton ZM→Cartesian chain with rigid and flexible paths
  and atom-major handoff; the eager reference remains for fallback.
- **Restraints:** frozen static input container and fused Triton forward/backward
  penalty kernel with tracked profiling evidence and baseline metadata under
  `tests/baselines/`.
- **Particle swarm:** angles-as-angles representation with quaternion
  canonicalisation and tangent projection, Haar-uniform initialisation,
  space-group minimal-image matching, optional identical-fragment permutation
  matching and wrapped velocity clamping at `pso_clamp_frac` of the periodic
  span for translations and torsions and `2 * pso_clamp_frac` (20% at the
  default `pso_clamp_frac=0.10`) for quaternion components. The defaults are
  documented on `RunSettings`/`ParticleSwarmSettings`.

### Configuration, packaging and tooling

- **Configuration:** pydantic-settings bind flat `GALLOP_<FIELD>` environment
  variables (for example `GALLOP_BACKEND`, `GALLOP_TRITON_BLOCK_S`,
  `GALLOP_ALLOW_COMPILE`, `GALLOP_COMPILE_MODE`, `GALLOP_PSO_*`) into the
  grouped settings. Legacy environment variables are removed, not aliased.
- **Dependencies:** Python >= 3.11; added `pydantic`, `pydantic-settings`,
  `spglib>=2.6.0` and `gemmi>=0.7.5`; optional `ui` and `cuda` extras;
  `torch==2.7.1` pinned with the validated Triton stack.
- **Tests:** pytest suite with CPU/Triton/slow/UI markers, repository-owned
  example/synthetic data, per-backend golden fixtures and baseline metadata,
  promoted comparison/profiling tools, and CI gates for lint, format, strict
  mypy, import-linter contracts, packaging (wheel/sdist build, distribution
  content verification and isolated wheel import), the CPU suite and a combined
  CPU+UI coverage run with a package-level 80% floor over the whole package.
  (The temporary archived-probe directory from the original refactor has since
  been removed; see the Unreleased section.)
- **Typing:** `py.typed` ships with the package; mypy runs in strict mode for
  every package area (`core`, `io`, `config`, `api`, `optim`, `app`, `report`
  and the shared result/errors modules), including a UI-dependency type-check
  gate in CI; full annotations and docstrings are enforced across active package
  code, tests and tools.
- **Documentation:** README examples updated for the current API and a
  migration table added for 0.1.x users; this changelog added.
