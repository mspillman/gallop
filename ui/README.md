# GALLOP Browser UI

GALLOP's browser interface is a local FastAPI server serving a prebuilt
React/TypeScript single-page application. Scientific execution still goes
through `gallop.api.Runner`; the UI is a thin optional adapter and browser
client.

## Stack and architecture

| Layer | Implementation | Notes |
|---|---|---|
| Backend | FastAPI + Uvicorn | Typed Pydantic request/response contracts, OpenAPI at `/api/docs`, SSE streaming, static SPA hosting on the same origin. |
| Compute | Spawned worker process per run | Calls `gallop.api.Runner` unchanged through a reporter bridge. Cancellation is cooperative at iteration boundaries with a controlled process-termination fallback; no shell process-killing. |
| Frontend | React + Vite + TypeScript | Hand-built design system, ECharts charts, vendored 3Dmol.js, offline assets, no CDN or network at runtime. |
| Workspace | Filesystem store | Uploads, drafts, runs, snapshots, artifacts, presets and settings documents live under the platform user workspace root. Nothing is written to the server process CWD. |

The Python backend lives in `src/gallop/ui/`. Frontend source, tests and build
configuration live in `ui/frontend/`; the built static bundle is committed under
`src/gallop/ui/static/` and ships as package data.

### Repository layout

```
src/gallop/ui/
├── server.py          # FastAPI app, routes, SSE, static hosting, launcher
├── models.py          # Pydantic API contracts
├── workspace.py       # Workspaces, uploads, drafts, examples, presets, settings docs
├── validation.py      # Parse-only validation, structure preview, issues, RunPlan
├── capabilities.py    # GPU/Triton/compile probe + resolved backend preview
├── settings_schema.py # Settings metadata, defaults, diffs, built-in presets
├── runs.py            # Run registry, queue, worker supervision, artifacts, compare
├── job_worker.py      # Spawned worker invoking Runner + reporter bridge + series writers
├── gpx_profile.py     # GSAS-II profile series extraction
└── static/            # Built frontend bundle (Vite output; shipped in wheel/sdist)
ui/frontend/           # React + Vite + TypeScript source, public assets, frontend tests
tests/ui/              # Backend API contract and real tiny-run tests
tests/tools/ui_smoke.py # Live-server end-to-end smoke test
```

## Install and run

The UI backend and visualization dependencies are part of the base package
install declared in `pyproject.toml`; no separate requirements file is needed.
For GPU/CUDA version selection, including older Turing and CUDA 11.8/12.x
stacks, see [Local Installation](../README.md#local-installation) in the main
README.

```bash
pip install -e .
gallop-ui
# or: python -m gallop.ui.server --port 8765
```

Useful flags: `--host` (default `127.0.0.1`), `--port` (default `8765`),
`--no-browser`, `--workspace-root <dir>` (default: platform user location, e.g.
`~/Documents/gallop`). `--no-browser` is useful for remote hosts.

`gallop-ui` starts the server on `127.0.0.1` and opens the browser unless
`--no-browser` is given. The browser is only opened for loopback hosts
(`127.0.0.1`, `localhost`, `::1`); a non-loopback `--host` never opens one. The
built frontend assets are included in the package as `gallop/ui/static` (source
checkout: `src/gallop/ui/static`), so Node is not needed at runtime.

### Frontend development

```bash
# terminal A: backend on 8765
python -m gallop.ui.server --port 8765 --no-browser

# terminal B: Vite dev server on 5173 with /api proxy to 8765
cd ui/frontend
npm ci
npm run dev
```

Rebuild the committed static bundle after changing frontend source:

```bash
cd ui/frontend
npm run build   # writes src/gallop/ui/static/
```

### Remote server over SSH tunnel

```bash
# server
gallop-ui --no-browser --port 8765
# laptop
ssh -L 8765:127.0.0.1:8765 user@server
# browser: http://localhost:8765/
```

Non-loopback `--host` is allowed with a warning, but token authentication for
remote binding is not implemented; use an SSH tunnel or a trusted network only.

## Tests and smoke

```bash
# Backend contract + real tiny CPU run tests
PYTHONPATH=src python -m pytest tests/ui -q

# Optional visualization tests
PYTHONPATH=src python -m pytest tests/report/test_viz.py -q

# Frontend typecheck, unit/component tests, production build
cd ui/frontend
npm run typecheck
npm test
npm run build

# Live end-to-end smoke (starts server on a free loopback port, SSE, real tiny run,
# best CIF + archive download, workspace-only writes, frontend/vendor assets)
PYTHONPATH=src python tests/tools/ui_smoke.py
```

## Screens and workflows

Global shell: left navigation rail (collapsible), workspace switcher + create
workspace, active-run status pill with progress, light/dark theme toggle,
keyboard shortcuts overlay (`?`), toasts, skip link, landmarks and visible
focus rings.

| Screen | Route | Capabilities |
|---|---|---|
| **Start** | `/` | New run, packaged examples (open in Setup or solve immediately with defaults), system readiness and recent runs. |
| **Setup — Data** | `/setup/data` | Program cards for DASH, GSAS-II, TOPAS and SHELX; drag-and-drop and labelled keyboard upload controls; role table with hashes/sizes; content-bound GSAS `.gpx` trust acknowledgement; observed-pattern preview (DASH and GSAS-II) and dataset statistics; optional `.dbf` role; no same-name overwrite. |
| **Setup — Structure & restraints** | `/setup/structure` | Display name, temperature, Remove-H toggle, H-torsion conflict resolution, live cell/space-group and fragment DoF summary, duplicate Z-matrix, structured restraint editor, and ring-bond highlighting/opening (select a detected ring-closing bond from the list, optionally add a distance restraint across the opened ring, mark one non-hydrogen ring torsion refinable in a derived draft Z-matrix whose original upload is preserved with a Restore original action, and auto-rename duplicate labels with a warning). |
| **Setup — Search & hardware** | `/setup/settings` | Top toolbar with Setting detail (Standard/Advanced/Expert with hidden-change count derived only from fields that would be rendered in this step for the current settings, including conditional controls, plus a Structure/restraint change shortcut for cross-step fields such as temperature and restraints; temperature sits in a fixed Advanced disclosure on Structure & restraints) and Preset selector (diff preview shows preset changes, will-reset rows, launch-option diffs and warnings before removing/changing restraints, temperature, structure name or tuning modes), cards ordered Plan → Search population → Local optimisation → Reflections & corrections → Hardware → (Expert backend & compilation) → Performance check, Standard-level “Performance tuning: Auto (recommended)” master switch (manual overrides under Advanced/Expert, Custom status for mixed modes), Swarms hidden while Auto particle count is on, schema `option_labels` for friendly enums, CUDA kernel summary on Hardware, profile χ² optimisation (DASH-only), Multiple GPUs offered only when at least two CUDA devices are available, unavailable device cards shown as non-radio alerts outside the radio group, and Performance check panel with Estimate / Recompute ignoring cache / Stop waiting, active-run disabling based on host-wide active or queued runs and structured-409 handling, single-flight probes, stale-estimate retention only in the panel with shared summaries ignoring stale resolutions, summary line and collapsible measurement details. |
| **Setup — Review & launch** | `/setup/review` | Blocking issues, per-file GSAS `.gpx` acknowledgement, input hashes, structure snapshot, full-width “How this will run” strip (effective particles/source, device/backend, estimated local-optimisation time, tuning status) with a Details drawer reusing the Performance check panel, effective run plan driven by the shared particle summary (stale estimates show current settings or `Auto — pending` with stale markers rather than stale values), hardware/backend notes, de-duplicated warnings, changed-settings drawer including launch options and hidden-by-detail tags, save preset and launch (automatically queues behind a host-wide active or queued run). Estimate never runs automatically on Review. |
| **Runs** | `/runs`, `/runs/:id` | Active/queue and history tabs, search/filter, compare cart (2–4 runs), cancel/delete confirmations, rerun, duplicate, archive download, live SSE monitor with reconnect and snapshot fallback, auto particle count shown as `Auto — resolving…` until `tuning.resolved` (or `Auto — not resolved (run ended before tuning completed)` for terminal runs without a resolution), tuning/preparing phase status in the active-run pill and monitor, collapsible **Performance tuning** card (summary line by default, auto-expanded on fallback/warnings, suppressed when no tuning work occurred) with effective particles, stop reason, sample dispersion, probe/run CUDA kernel match and cache/fallback context, tuning warnings de-duplicated from generic Runner warnings, convergence/event timeline, OOM recovery (switches to Manual at up to half the previous effective population where reducible, halves/caps reflections without raising lower values, lowers Auto memory/particle caps monotonically and enables memory warm-up) and logs. |
| **Results** | `/results/:id` | Metric tiles; Structure (vendored 3Dmol.js viewer + text fallback), Convergence, Swarms, Profile (DASH profile χ²; static extracted GSAS-II `.gpx` profile), Iterations and Files tabs; provenance drawer with downloads. |
| **Compare** | `/compare?ids=...` | 2–4 run metrics table, settings diff, convergence overlay, side-by-side structures, compatibility notice and JSON export. |
| **Presets** | `/presets` | Built-in and user presets with export and delete, plus save-current-draft-as-preset (warns and offers opt-out for restraints, collection temperature, structure name and non-default launch options). Applying from this screen uses the same shared diff preview and destructive warnings as Setup before replacing the draft, then opens Setup. |
| **Help & Docs** | `/help/:topic` | Offline quickstart, data preparation, restraint guide, searchable settings reference, results guide, troubleshooting and diagnostics. |

## Backend contracts and API

- **No duplicated optimisation logic:** the spawned worker builds a
  `RunRequest` from the run snapshot and calls
  `Runner(request, reporter=Reporter()).run()`. The FastAPI server process only
  supervises the worker, stores state and serves artifacts; compute, backend
  selection and series generation stay in the project modules. The
  memory-friendly warm-up performs a single gradient-free particle evaluation
  through those project modules before optimisation.
- **Reporter bridge:** `Runner` callbacks become typed iteration, local
  progress, learning-rate, warning and log events. CIFs and downsampled series
  are written inside the run folder.
- **Input staging:** uploaded files are stored under name-and-content-addressed
  IDs (`sha256(name:content)[:12]`), so identical bytes under two names are
  stored twice. Validation stages them under the workspace root; run snapshots
  copy them into the run folder under their original names so existing parsers
  need no CWD access.
- **Typed validation boundary:** drafts store raw settings JSON for
  intermediate states; `POST /validate` validates with `RunSettings`, builds a
  parse-only `Crystal`, resolves restraints and returns structured issues.
- **GSAS-II trust acknowledgement:** acknowledgements are content-bound tokens
  (`gsas_pickle:<primary_gpx_sha256>`) recorded in draft/snapshot state, so
  replacing a `.gpx` input requires a fresh acknowledgement.
- **Run snapshots:** launches copy inputs and write `request.json`,
  `settings.json` and `snapshot.json`, then freeze the run folder.
  `manifest.json`, `log.txt` and the archive ZIP are written on finalisation
  (including startup-interrupted runs).
- **Lifecycle:** `queued → preparing → learning_rate → running → finalising →
  completed | failed | cancelled | interrupted`. Auto-tuned runs may pass
  through a distinct `tuning` preparation phase (snapshot status remains
  `preparing`) before timed iterations; the worker emits `tuning.resolved` with
  resolved values and warnings. One compute worker is active at a time;
  launching while a run is active queues the new run automatically. Startup
  marks non-terminal runs as interrupted and writes their final log and
  manifest. Cancellation is cooperative with a grace fallback.
- **Tuning preflight and provenance:** `POST /api/v1/workspaces/{id}/tuning/estimate`
  accepts `{draft, force_refresh}` and returns the resolved tuning summary,
  warnings and effective settings summary without launching a run or mutating
  the draft. The frontend single-flights estimate requests, stops waiting and
  aborts the browser request across workspace/draft switches (a server probe
  already in flight may still finish and fill the cache, and a later estimate
  may wait behind it), resets and sequence-guards its host-wide active/queued
  run poll on workspace switches, and disables probing while a run is active or
  queued anywhere on the host; the server guard for that race returns a
  structured 409 (`code: gpu_run_active`, `path: run.device`), which the panel
  surfaces as a non-destructive warning. Launch/rerun requests racing an
  in-flight estimate receive a structured 409 (`code: estimate_in_progress`)
  until the server probe finishes. Manual overrides always win; particle-count auto-tuning and CUDA
  kernel block auto-tuning are both default and are controlled together by the
  Standard-level Performance tuning master switch (individual overrides under
  Advanced/Expert). Auto particle count
  (`pso.particle_count_mode=auto_throughput`) optimises per-local-step
  throughput on a single CUDA device, probes a fixed whole-swarm grid
  independent of the hidden manual `n_swarms`, keeps particles per swarm
  (`swarm_size`) fixed, repeats measurement passes (three alternating-order
  passes by default, combining timed samples per candidate) and selects the
  number of swarms (`n_swarms`) with the highest measured per-step throughput
  (argmax; ties prefer the smaller candidate); on CPU,
  multi-GPU or probe failure it falls back to configured counts, clamped to a
  positive `auto_max_particles` cap when set, with a non-blocking warning. v1
  does not implement internal step chunking or multi-GPU tuning. Auto CUDA kernel blocks
  (`backend.triton_block_mode=auto`, `backend.intensity_triton_blocks=auto`)
  tune fused kernels and fall back to tested defaults with warnings on
  unsupported hardware/backends. Probe results are cached under
  `<workspace>/tuning_cache/` with content-only structure fingerprints,
  deterministic backend metadata and all backend/CUDA kernel settings, so estimates
  are reusable by matching runs and backend/CUDA kernel changes invalidate them.
  Resolved effective values and provenance (source, cache key/age, fallback
  reason, stop reason, probe/run kernel blocks, sample dispersion, timings and
  memory) are recorded in `metadata.tuning`,
  `provenance.metadata.tuning`, `settings_summary` and the run snapshot at
  preparation/launch.
- **Backend preview:** capabilities mirror `Runner._build_metadata` so hardware
  and review screens show requested vs resolved backend, device, compile and
  Triton availability with concrete blocking errors.

API summary under `/api/v1`: health/system resources, settings metadata,
examples, presets, settings documents/import, workspaces (list/create/get/
delete), uploads (upload/list/delete and duplicate-zmatrix), draft read/write,
validation, tuning estimate, run launch/list/detail/events/cancel/rerun/duplicate/delete,
artifacts, convergence/swarm/profile series, structure CIF, log and compare.
OpenAPI schema: `/api/openapi.json`; docs: `/api/docs`.

SSE frames carry `id: <n>` and `data: {"id","type","data","timestamp"}`;
transient `local.progress` frames carry no `id:`. Reconnect resumes from
`Last-Event-ID` (or `?after=`), with replay for finished runs and a heartbeat
while idle.

### Workspace layout

```
<workspace-root>/
├── workspaces/<workspace-id>/
│   ├── meta.json
│   ├── uploads/                 # name+content-addressed files + index.json
│   ├── draft.json               # versioned draft
│   ├── tuning_cache/            # schema-versioned tuning probe cache
│   └── runs/<run-id>/
│       ├── inputs/              # original-name snapshot of exact run inputs
│       ├── request.json
│       ├── settings.json
│       ├── snapshot.json
│       ├── manifest.json        # written at finalisation
│       ├── log.txt
│       ├── worker_output.log
│       ├── outputs/
│       │   ├── cifs/
│       │   ├── series/          # swarm_<n>.json, profile_<n>.json (or profile_gpx.json), convergence.csv
│       │   ├── <slug>_best.cif
│       │   └── <slug>_results_<run-id>.zip
│       ├── work/                # scratch for optimiser CIF writes
│       └── events.jsonl
└── library/
    ├── presets.json             # user presets
    └── settings/*.json          # settings documents importable in Setup
```

## Current limits and deferred features

- Trajectory animation playback/export and per-device multi-GPU local-step
  progress are not implemented; multi-GPU progress is iteration-grained.
- Remote-mode token authentication for non-loopback binding is not
  implemented; use an SSH tunnel or trusted network.
- Legacy `GALLOP_results/<date>/*.zip` archive browsing is not implemented;
  archives are downloadable from each terminal run's monitor/Results.
- Settings-document save/export and a standalone library browser are not
  exposed in the UI; preset export/apply and settings import (Setup › Import
  settings) are available.
- GSAS-II, TOPAS and SHELX file roles and parser wiring exist, but only the
  packaged DASH examples are covered by end-to-end repository tests.
- Profile χ² optimisation and ratio to Pawley are DASH-only; GSAS-II runs plot
  the static observed/calculated profile extracted from the input `.gpx`.
- Multi-run profile overlay is deferred when inputs match; per-run profile tabs
  are available (DASH profile χ² and GSAS-II static profiles).
- Compare accepts 2–4 runs; the UI and backend both enforce the limit.
- Upload size is capped at 50 MB per file.
- Presets marked illustrative are not domain-approved scientific presets.
- Automatic particle-count tuning supports single CUDA devices only; on CPU,
  multi-GPU, other unsupported contexts or probe failure auto population falls
  back to the configured counts, clamped to a positive `auto_max_particles` cap
  when set, with a non-blocking warning and fallback provenance. v1 auto
  population keeps particles per swarm (`swarm_size`)
  fixed and selects the number of swarms (`n_swarms`), and does not implement
  internal local-step chunking or multi-GPU tuning. The Multiple GPUs device
  choice is only shown when at least two available CUDA devices are detected.
  CUDA kernel block auto-tuning (the default) falls back to tested defaults on
  unsupported hardware/backends. Particle probing uses a best-effort
  `auto_probe_seconds` budget checked between probe steps and candidates rather
  than preempting a prepare, compile or single timed step; CUDA kernel block
  probing uses separate per-family budgets (candidate timeout, per-family time
  budget, warm-up and repeats) and may run/cache on first use, so the UI does
  not promise a single combined probe-time bound.
- Frontend types are hand-maintained against the Pydantic API models rather
  than generated from OpenAPI.
