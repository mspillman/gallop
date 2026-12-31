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

The UI backend dependencies are the optional `ui` extra declared in
`pyproject.toml`; no separate requirements file is needed.

```bash
pip install -e ".[ui]"
gallop-ui
# or: python -m gallop.ui.server --port 8765
```

Useful flags: `--host` (default `127.0.0.1`), `--port` (default `8765`),
`--no-browser`, `--workspace-root <dir>` (default: platform user location, e.g.
`~/Documents/gallop`). `--no-browser` is useful for remote hosts.

`gallop-ui` starts the local server and opens the browser unless `--no-browser`
is given. The built frontend assets in `src/gallop/ui/static/` are included in
the package, so Node is not needed at runtime.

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

### Optional visualization extra

`py3dmol` and `matplotlib` are only needed for the standalone trajectory
animation HTML writer and the `find_learning_rate(plot=True)` matplotlib plot:

```bash
pip install -e ".[viz]"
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
# Backend contract + real tiny CPU run tests (requires the ui extra)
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
| **Start** | `/` | New run and packaged examples, system readiness, recent runs. |
| **Setup — Data** | `/setup/data` | Program cards for DASH, GSAS-II, TOPAS and SHELX; drag-and-drop and accessible uploads; role table with hashes/sizes; GSAS `.gpx` trust acknowledgement; DASH profile χ² and step; optional `.dbf` role; no same-name overwrite. |
| **Setup — Structure** | `/setup/structure` | Display name, temperature, Remove-H toggle, H-torsion conflict resolution, live cell/space-group/reflections/resolution/DoF, fragment table and structured restraint editor. |
| **Setup — Run settings** | `/setup/settings` | Preset cards with diff preview, Standard/Advanced/Expert disclosure, changed-field markers, section reset, run plan, device cards and multi-GPU split, resolved backend preview, optimiser and LR controls, PSO and backend/compile options. |
| **Setup — Review & launch** | `/setup/review` | Blocking issues, acknowledgements, input hashes, structure snapshot, run plan, hardware/backend notes, warnings, settings diff, save preset, launch or add to queue. |
| **Runs** | `/runs`, `/runs/:id` | Active/queue and history tabs, search/filter, compare cart, cancel/delete confirmations, rerun, duplicate, archive download, live SSE monitor with reconnect and snapshot fallback, convergence/event timeline, OOM recovery and logs. |
| **Results** | `/results/:id` | Metric tiles; Structure (vendored 3Dmol.js viewer + text fallback), Convergence, Swarms, Profile, Iterations and Files tabs; provenance drawer with downloads. |
| **Compare** | `/compare?ids=...` | 2–4 run metrics table, settings diff, convergence overlay, side-by-side structures, compatibility notice and JSON export. |
| **Library** | `/library/:section` | Built-in and user presets, settings documents, packaged examples and run archives. |
| **Help & Docs** | `/help/:topic` | Offline quickstart, data preparation, restraint guide, searchable settings reference, results guide, troubleshooting and diagnostics. |

## Backend contracts and API

- **No duplicated science:** the worker builds a `RunRequest` from the run
  snapshot and calls `Runner(request, reporter=Reporter()).run()`. The server
  never imports optimiser internals to compute results.
- **Reporter bridge:** `Runner` callbacks become typed iteration, local
  progress, learning-rate, warning and log events. CIFs and downsampled series
  are written inside the run folder.
- **Input staging:** uploaded files are content-addressed; validation stages
  them under the workspace root; run snapshots copy them into the run folder
  under their original names so existing parsers need no CWD access.
- **Typed validation boundary:** drafts store raw settings JSON for
  intermediate states; `POST /validate` validates with `RunSettings`, builds a
  parse-only `Crystal`, resolves restraints and returns structured issues.
- **Run snapshots:** launches copy inputs, write `request.json`,
  `settings.json` and `manifest.json`, and freeze the run folder.
- **Lifecycle:** `queued → preparing → learning_rate → running → finalising →
  completed | failed | cancelled | interrupted`. One compute worker is active
  at a time; startup marks non-terminal runs as interrupted. Cancellation is
  cooperative with a grace fallback.
- **Backend preview:** capabilities mirror `Runner._build_metadata` so hardware
  and review screens show requested vs resolved backend, device, compile and
  Triton availability with concrete blocking errors.

API summary under `/api/v1`: health/system resources, settings metadata,
examples, presets, settings documents/import, workspaces, uploads, examples,
draft read/write, validation, run launch/list/detail/events/cancel/rerun/
duplicate/delete, artifacts, convergence/swarm/profile series, structure CIF,
log and compare. OpenAPI schema: `/api/openapi.json`; docs: `/api/docs`.

SSE frames use `id: <n>` and `data: {"id","type","data","timestamp"}`;
reconnect resumes from `Last-Event-ID` (or `?after=`), with replay for finished
runs and a heartbeat while idle.

### Workspace layout

```
<workspace-root>/
├── workspaces/<workspace-id>/
│   ├── meta.json
│   ├── uploads/                 # content-addressed files + index.json
│   ├── draft.json               # versioned draft
│   └── runs/<run-id>/
│       ├── inputs/              # original-name snapshot of exact run inputs
│       ├── request.json
│       ├── settings.json
│       ├── manifest.json
│       ├── log.txt
│       ├── worker_output.log
│       ├── outputs/
│       │   ├── cifs/
│       │   ├── series/          # swarm_<n>.json, profile_<n>.json, convergence.csv
│       │   ├── <slug>_best.cif
│       │   └── <slug>_results_<run-id>.zip
│       ├── work/                # scratch for optimiser CIF writes
│       ├── events.jsonl
│       └── snapshot.json
└── library/
    ├── presets.json             # user presets
    └── settings/*.json          # user settings documents
```

## Current limits and deferred features

- Trajectory animation playback/export and per-device multi-GPU local-step
  progress are not implemented; multi-GPU progress is iteration-grained.
- Remote-mode token authentication for non-loopback binding is not
  implemented; use an SSH tunnel or trusted network.
- Legacy `GALLOP_results/<date>/*.zip` archive browsing is not implemented;
  run archives are listed from run snapshots.
- GSAS-II, TOPAS and SHELX file roles and parser wiring exist, but only the
  packaged DASH examples are covered by end-to-end repository tests.
- Multi-run profile overlay is deferred when inputs match; per-run profile tabs
  are available.
- Upload size is capped at 50 MB per file.
- Presets marked illustrative are not domain-approved scientific presets.
- Frontend types are hand-maintained against the Pydantic contracts with
  contract tests rather than generated from OpenAPI.
