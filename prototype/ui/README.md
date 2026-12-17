# GALLOP Browser UI Prototype

A runnable, isolated vertical slice of the browser interface redesign guided by
[`plans/ui_redesign_plan.md`](../../plans/ui_redesign_plan.md).

Everything in this prototype lives under `prototype/ui/`. No existing package, Streamlit app,
test, plan or configuration file was modified. Scientific execution still goes through the
existing `gallop.api.Runner` unchanged; the prototype is a thin adapter + browser client.

---

## 1. Stack and architecture

| Layer | Choice | Notes |
|---|---|---|
| Backend | **FastAPI + Uvicorn** (prototype-local install) | Typed Pydantic request/response contracts, OpenAPI at `/api/docs`, SSE streaming, static SPA hosting on the same origin. |
| Compute | **Spawned worker process per run** calling `gallop.api.Runner` unchanged | Reporter bridge turns callbacks into queue events; no duplicated PSO/LO/learning-rate loop; cancellation is cooperative at iteration boundaries with a 5 s grace fallback to controlled process termination (no `pkill`). |
| Frontend | **React 19 + Vite 6 + TypeScript** SPA | Hand-built design system, custom lightweight SVG charts (no chart library), vendored 3Dmol.js (offline), no CDN/fonts/network at runtime. |
| Workspace | Filesystem store under `prototype/ui/var/` (override with `--workspace-root` or `GALLOP_UI_WORKSPACE_ROOT`) | Uploads, draft, runs, snapshots, artifacts, presets and settings docs. Nothing is written to the server process CWD. |

The shared Python venv at `/home/mark/Documents/gallop-refactor/.venv` contains the scientific
dependencies (`torch`, `pydantic`, `gemmi`, `spglib`, `pytest`, ...) but **not** FastAPI/Uvicorn.
The prototype does not mutate that venv; its server dependencies are installed into a
prototype-local target folder:

```
prototype/ui/backend/.deps/        # gitignored, installed from requirements.txt
```

Install / refresh those dependencies with `uv` (already present on this machine):

```bash
cd /home/mark/Documents/gallop-refactor-ui-prototype
uv pip install --target prototype/ui/backend/.deps \
  --python /home/mark/Documents/gallop-refactor/.venv/bin/python \
  -r prototype/ui/backend/requirements.txt
```

The server and worker auto-add `src/`, `prototype/ui/backend/` and `.deps/` to `sys.path`, so
no manual `PYTHONPATH` is needed when running from this worktree.

### Repository layout

```
prototype/ui/
├── backend/
│   ├── server.py          # FastAPI app, routes, SSE, static hosting, launcher
│   ├── models.py          # Pydantic API contracts
│   ├── workspace.py       # Workspaces, uploads, drafts, examples, presets, settings docs
│   ├── validation.py      # Parse-only validation, structure preview, issues, RunPlan
│   ├── capabilities.py    # GPU/Triton/compile probe + resolved backend preview
│   ├── settings_schema.py # Settings metadata, defaults, diffs, built-in presets
│   ├── runs.py            # Run registry, queue, worker supervision, artifacts, compare
│   ├── job_worker.py      # Spawned worker invoking Runner + Reporter bridge + series writers
│   └── requirements.txt
├── frontend/              # React + Vite + TS SPA (dist/ gitignored; build before serving)
│   ├── public/vendor/3Dmol-min.js (+ LICENSE)
│   └── src/{screens,components,state.tsx,api.ts,...}
├── scripts/smoke.py       # Live-server end-to-end smoke test (SSE, real run, downloads)
├── tests/                 # pytest API contract + real tiny-run tests
├── README.md
└── PARITY_CHECKLIST.md
```

---

## 2. Start commands

### Production-style (server serves the built SPA)

```bash
cd /home/mark/Documents/gallop-refactor-ui-prototype

# One-time: install prototype-local Python deps and build the frontend
uv pip install --target prototype/ui/backend/.deps \
  --python /home/mark/Documents/gallop-refactor/.venv/bin/python \
  -r prototype/ui/backend/requirements.txt
cd prototype/ui/frontend && npm install && npm run build && cd ../../..

# Run (loopback only by default; opens a browser unless --no-browser)
/home/mark/Documents/gallop-refactor/.venv/bin/python prototype/ui/backend/server.py --port 8765
# open http://127.0.0.1:8765/
```

Useful flags: `--host` (default `127.0.0.1`), `--port` (default `8765`), `--no-browser`,
`--workspace-root <dir>` (default `prototype/ui/var`).

`dist/` is not committed; run `npm run build` after a clean checkout. The frontend dist is
already built in this worktree on disk (gitignored).

### Frontend dev mode (hot reload)

```bash
# terminal A: backend on 8765
/home/mark/Documents/gallop-refactor/.venv/bin/python prototype/ui/backend/server.py --port 8765 --no-browser

# terminal B: Vite dev server on 5173 with /api proxy to 8765
cd prototype/ui/frontend && npm run dev
# open http://127.0.0.1:5173/
```

### Tests, typecheck and smoke

```bash
cd /home/mark/Documents/gallop-refactor-ui-prototype

# Backend contract + real tiny CPU run tests
/home/mark/Documents/gallop-refactor/.venv/bin/python -m pytest prototype/ui/tests -q

# Frontend typecheck, unit/component tests, production build
cd prototype/ui/frontend
npm run typecheck
npm test
npm run build
cd ../../..

# Live end-to-end smoke (starts server on a free loopback port, SSE, real tiny run,
# best CIF + archive download, workspace-only writes, frontend/vendor assets)
/home/mark/Documents/gallop-refactor/.venv/bin/python prototype/ui/scripts/smoke.py
```

### Remote server over SSH tunnel

```bash
# server
python prototype/ui/backend/server.py --no-browser --port 8765
# laptop
ssh -L 8765:127.0.0.1:8765 user@server
# browser: http://localhost:8765/
```

Non-loopback `--host` is allowed with a warning, but token authentication for remote binding
is **not** implemented in this prototype (see Deferred items). Use an SSH tunnel or trusted
network only.

---

## 3. Screens and workflows implemented

Global shell: left navigation rail (collapsible), workspace switcher + create workspace,
active-run status pill with progress, light/dark theme toggle, keyboard shortcuts overlay
(`?`), toasts, skip link, landmarks and visible focus rings.

| Screen | Route | Implemented |
|---|---|---|
| **Start** | `/` | Hero with New run / Try Famotidine, dismissible 3-step onboarding checklist, live system readiness (GPU inventory, auto backend resolution, Torch/Triton versions, workspace path, env overrides), packaged example cards, recent runs table with loading/error/empty states. |
| **Setup — Data** | `/setup/data` | Example shortcuts, programme cards (DASH, GSAS-II, TOPAS experimental, SHELX experimental) with required-file checklists, drag-and-drop + keyboard-accessible Browse uploads, role table with SHA/size/status/remove, GSAS `.gpx` pickle trust notice requiring acknowledgement, DASH profile χ² + step (disabled with reason for other programmes), data impact summary, optional `.dbf` MDB role, proof of no same-name overwrite. |
| **Setup — Structure** | `/setup/structure` | Editable display name with safe slug preview, temperature, Remove-H toggle, blocking H-torsion conflict card with explicit choice (include H + recorded override, or regenerate/cancel), live unit cell/space group, reflections/resolution/wavelength/Pawley χ², fragment table with displayed/internal DoF, structured restraint editor (distance/angle/torsion, atom-label autocomplete from loaded fragments, target+unit, weight > 0, row duplicate/delete, inline issues, weight type selector). |
| **Setup — Run settings** | `/setup/settings` | Preset cards with diff-preview modal and undo toast, Standard/Advanced/Expert disclosure, "show only changed", changed-field dots, section reset, run plan, hardware device cards + multi-GPU split editor with total %/equal split, resolved backend preview (requested → resolved + reasons + error blocking), local optimiser + LR mode, calculation options, particle swarm, expert PSO representation flags and backend/compile controls, live particle/plan totals. |
| **Setup — Review & launch** | `/setup/review` | Blocking issue panel, acknowledgements, inputs/hashes, structure snapshot, effective run plan, resolved hardware/backend notes, planned outputs, warnings list, changed-settings drawer, Save as preset, Launch run / Add to queue, `Ctrl/⌘+Enter`. |
| **Runs** | `/runs`, `/runs/:id` | Active & queue tab + history tab with search/status filters, compare selection cart (2–4 runs), cancel/delete confirmations, rerun from snapshot, duplicate to draft, archive download, loading/empty states. Live monitor: persistent SSE stream with snapshot polling fallback and reconnect state, phase/iteration progress bar (honest indeterminate phases + local-step limitation note), elapsed/ETA, best χ² sparkline/convergence chart with event markers, event timeline, artifacts list, structured OOM/failure panel with recovery actions and "Duplicate with reduced load", cancellation modal, completed/cancelled banners, log viewer with auto-scroll + download, provenance/metadata panel. |
| **Results** | `/results/:id` | Metric tiles (best χ², best with H, profile χ²/ratio, best iteration, elapsed, backend/device/seed), tabs: **Structure** (vendored 3Dmol.js viewer with hide-H/unit-cell/style/reset/CIF controls + accessible text summary + WebGL fallback), **Convergence** (SVG line chart, log-Y, iteration/elapsed x-axis, click-to-select iteration, event markers, table toggle, CSV download, learning-rate status card), **Swarms** (downsampled strip plot by sub-swarm, best highlight, log scale, percentiles, table, JSON download), **Profile** (DASH-only observed/calculated + ΔI/σ residual chart, stats tiles, table, JSON download, clear unavailable states), **Iterations** (table + per-row structure/CIF), **Files** (artifact table + ZIP), Provenance drawer (inputs/hashes, launch/request/settings JSON, warnings, raw error). |
| **Compare** | `/compare?ids=...` | 2–4 run selector, metrics table with Δ for two runs, grouped settings diff, convergence overlay with shared palette, side-by-side structure viewers, input-compatibility notice, profile-overlay availability state, JSON summary export. |
| **Library** | `/library/:section` | Presets (built-in + user, apply with undo, export, delete), settings documents (list/load/export/delete/save current draft), examples, run archives list with downloads. |
| **Help & Docs** | `/help/:topic` | Offline Quickstart (local/remote), data preparation, Z-matrix/restraint guide, searchable settings reference generated from schema metadata, understanding results, troubleshooting, diagnostics/about with copyable JSON and env overrides. |

### Setup keyboard / accessibility behaviours

- `?` opens shortcuts; `Esc` closes modals/drawers; `Alt+←/→` moves Setup steps;
  `Ctrl/⌘+Enter` launches from Review when unblocked.
- Dialogs/drawers trap focus, restore focus on close, lock background scroll.
- Charts have accessible labels, hover tooltips, and "Show table" alternatives; the 3D viewer
  canvas is not keyboard-trapped and has an accessible text summary beside it.
- Status is always icon + text; colour is never the only signal; `prefers-reduced-motion` is
  respected.
- Draft changes are debounced server-side with optimistic concurrency; a non-destructive
  "changed in another tab" banner offers Reload or Keep local copy.

---

## 4. How the backend maps onto existing `gallop` contracts

- **No duplicated science:** `job_worker.run_job` builds one `RunRequest` from the snapshot and
  calls `Runner(request, reporter=Reporter()).run()`. The server never imports optimiser
  internals to compute results.
- **Reporter bridge:** `Runner` currently exposes `progress(update)` (before/after each
  iteration) and `warn(message)`. The bridge converts those into `iteration.started`,
  `iteration.completed`, `warning` and `log` events. After each iteration the worker moves the
  CIF written by the optimiser from the run's `work/` directory into `outputs/cifs/`, writes
  downsampled swarm/profile series, and records scheduled event markers (global update,
  torsion-shadowing removal, randomise-worst).
- **Input staging:** DASH `.sdi` files reference `.hcv/.pik/.tic/.dsl` by original filename.
  Uploads are content-addressed in `uploads/`; validation stages them into a temporary folder
  under the workspace root, and run snapshots copy them into `runs/<id>/inputs/` under their
  original names — so the existing parsers work with zero changes and nothing touches CWD.
- **Typed validation boundary:** the draft stores the effective settings as a raw JSON object
  so intermediate invalid states can be persisted; `POST /validate` parses it with
  `RunSettings.model_validate`, maps Pydantic errors to dotted field paths, builds a parse-only
  `Crystal` (no optimisation), resolves restraints via `Crystal.add_restraint`, and returns
  structured issues (`path`, `severity`, `code`, `message`, `action`, `requires_ack`).
  `RunSettings` remains the authoritative constraint model for launch.
- **Run snapshots:** at launch the server copies inputs, writes `request.json` (logical,
  relative paths), `settings.json` (effective `RunSettings`, including explicit H-torsion
  override), and records provenance/manifest. A run folder is immutable to later draft edits.
- **Artifacts:** per-iteration CIFs, `best_cif` copy of the lowest-χ² iteration, `settings.json`,
  `request.json`, `manifest.json`, `log.txt`, `series/convergence.csv`, downsampled
  `series/swarm_<n>.json` + `series/profile_<n>.json`, and a ZIP archive. Downloads are normal
  HTTP endpoints with `Content-Disposition`; artifact keys are resolved server-side from the
  run's snapshot allowlist (no client paths; path traversal rejected).
- **Lifecycle:** `queued → preparing → learning_rate (optional) → running → finalising →
  completed | failed | cancelled | interrupted`. One active compute worker at a time; additional
  launches queue with a position. Cancel is cooperative at the next iteration boundary (the
  reporter checks a multiprocessing event before each iteration) with a 5 s grace fallback to
  `Process.terminate()`; completed iterations/artifacts are finalized and preserved. Startup
  marks non-terminal runs from a previous server process as `Interrupted`.
- **Backend preview:** `capabilities.preview_backend` mirrors `Runner._build_metadata` using the
  public selector predicates, so Hardware/Review show requested vs resolved backend, device,
  fused/compile availability and concrete blocking errors for incapable explicit requests.

### API summary (`/api/v1`)

`GET /health`, `GET /system`, `GET /meta/settings`, `GET /examples`,
`GET|POST /presets`, `DELETE /presets/{id}`, `GET /presets/{id}/export`,
`GET|POST /settings/documents`, `DELETE /settings/documents/{id}`,
`GET /settings/documents/{id}/export`, `POST /settings/import`,
`GET|POST /workspaces`, `GET|DELETE /workspaces/{id}`, `GET|PUT /workspaces/{id}/draft`,
`POST /workspaces/{id}/files`, `DELETE /workspaces/{id}/files/{file_id}`,
`POST /workspaces/{id}/examples/{example_id}`, `POST /workspaces/{id}/validate`,
`POST /workspaces/{id}/runs`, `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/events` (SSE),
`POST /runs/{id}/cancel`, `POST /runs/{id}/rerun`, `POST /runs/{id}/duplicate`,
`DELETE /runs/{id}`, `GET /runs/{id}/artifacts/{key}`, `GET /runs/{id}/series/convergence`,
`GET /runs/{id}/series/swarm?index=N`, `GET /runs/{id}/series/profile?index=N`,
`GET /runs/{id}/structure?index=N&hide_h=true`, `GET /runs/{id}/log`,
`POST /runs/compare`. OpenAPI schema at `/api/openapi.json`, docs at `/api/docs`.

SSE frames use `id: <n>` and `data: {"id","type","data","timestamp"}`; reconnect resumes from
`Last-Event-ID` (or `?after=`/`?last_event_id=`), with replay for finished runs and a heartbeat
comment while idle.

### Workspace layout

```
<workspace-root>/
├── workspaces/<workspace-id>/
│   ├── meta.json
│   ├── uploads/                 # content-addressed files + index.json
│   ├── draft.json               # versioned draft (+ draft snapshot for conflicts)
│   └── runs/<run-id>/
│       ├── inputs/              # original-name snapshot of exact run inputs
│       ├── request.json
│       ├── settings.json
│       ├── manifest.json
│       ├── log.txt
│       ├── worker_output.log    # captured stdout/stderr from worker (if any)
│       ├── outputs/
│       │   ├── cifs/
│       │   ├── series/          # swarm_<n>.json, profile_<n>.json, convergence.csv
│       │   ├── <slug>_best.cif
│       │   └── <slug>_results_<run-id>.zip
│       ├── work/                # scratch for optimiser CIF writes (inside run folder)
│       ├── events.jsonl
│       └── snapshot.json
└── library/
    ├── presets.json             # user presets
    └── settings/*.json          # user settings documents
```

---

## 5. Real run evidence

The tests and smoke script execute genuine CPU runs through `Runner` on the packaged
Famotidine example with a tiny reference configuration (`1 GALLOP run × 2 iterations × 2 LO
steps, 1 swarm × 50 particles, CPU reference, seed 123, find_lr off`). Observed from
`prototype/ui/scripts/smoke.py`:

```
[ok] server healthy in 1.76s on http://127.0.0.1:<port>
[ok] frontend dist served (879 B index, 537792 B 3Dmol asset)
[ok] system: CUDA=True default backend=fused device=cuda:0
[ok] validation: P 1 21/c 1 · 228 reflections · 13 DoF · profile=True
[ok] launched run <run-id>
[ok] SSE stream: 21 events, 2 iterations, terminal=run.completed
[ok] completed: best χ²=1748.228 best_with_H=1766.177 profile χ²=622.10 backend=reference device=cpu
[ok] downloads: best CIF 2689 B, archive 44294 B (13 entries)
[ok] series/structure: swarm points=50, profile points=1004, CIF=famotidine_best.cif
[ok] workspace-only writes verified (no CWD side effects)
SMOKE PASSED
```

These numbers match a direct `Runner` invocation on the same settings (best χ² 1748.228,
best-with-H 1766.177, profile χ² 622.10). `tests/test_api.py` also covers a second complete
run with the learning-rate search enabled, queue + queued/active cancellation, compare,
duplicate, delete, presets, settings docs, legacy document migration, upload handling and
path-safety checks.

A live monitor screenshot session against the same server confirmed the UI streams SSE
updates, displays phase/iteration progress, ETA, best χ², convergence, artifacts and log lines
while a 25-iteration CPU run is executing.

---

## 6. What is real vs placeholder/deferred relative to the plan

### Implemented for real

- FastAPI typed API + SSE + static SPA serving; loopback default; workspace-only writes.
- Supervised real worker through `Runner`; real CIFs/series/archives; real cancel/queue;
  history, compare, duplicate/rerun/delete; real structure CIF endpoint (with H filtering for
  the viewer); real swarm and profile data from `RunResult`/`Crystal`.
- Workspace drafts with optimistic concurrency, uploads with SHA-256 and role detection,
  packaged example loading, parse-only structure/DoF summary and structured validation issues
  (missing files, parse errors, duplicate filenames, H-torsion conflict, invalid typed
  restraints, settings model constraints mapped to field paths, incapable explicit backend,
  multi-GPU split checks, non-DASH profile warning, event-frequency warnings, large-plan and
  animation placeholders).
- Structured restraint authoring using the existing typed `Restraint` contract and
  `Crystal.add_restraint` validation; atom-label autocomplete from fragment labels.
- Settings metadata for every `RunSettings` field (verified by test against
  `RunSettings.model_fields`), canonical defaults verified equal to packaged `Default.json`,
  Standard/Advanced/Expert disclosure, changed markers, section reset, diff view, preset
  preview/apply/undo, save preset, settings docs, import with field-level diff + legacy
  `run_settings + ui_state` migration (restraint strings → typed restraints, launch options).
- Results: 3D structure viewer (vendored 3Dmol.js; graceful WebGL fallback), convergence with
  event markers/table/CSV, swarm distribution (sampled) + percentiles, DASH profile +
  residual + stats, iteration table, artifacts/ZIP, provenance drawer.
- Dark theme tokens, responsive desktop layout, focus management, reduced motion, keyboard
  shortcuts, accessible table fallbacks.
- Backend tests, frontend unit/component tests, typecheck, production build, live smoke script.

### Partial / prototype approximations

| Area | Current prototype behaviour | Plan target |
|---|---|---|
| Local-step progress | Not streamed; monitor states iteration granularity honestly | Throttled `local_progress` stream |
| Learning-rate phase | Distinct phase indicator + selected lr recorded in snapshot/provenance; no sweep curve or trial progress | Live LR progress + interactive sweep plot |
| Multi-GPU | Device cards, split editor, % validation, capability preview, aggregate-only messaging; no live multi-GPU run on this single-GPU host | Real multi-GPU split + aggregate progress verified on ≥2 GPUs |
| Trajectory animation | Flag passed to `Runner` (`save_trajectories`) with cost/placeholder warning; no playback or HTML artifact generated | Playback controls + standalone HTML artifact |
| GSAS-II / TOPAS / SHELX | Programme cards, role/extension validation, parse wiring through existing parsers; DASH exercised with repo examples; no external datasets used for other programmes | Parity test matrix per programme |
| Structure viewer | Works in WebGL-capable browsers; headless Firefox without WebGL shows an explicit fallback panel (verified via screenshot) | Full 3D interactions (labels, selection, linked compare rotation) |
| Presets | `Library default` (canonical) + `Quick trial` and `Memory-friendly check` marked **Illustrative**; no domain-approved production presets | Maintainer-curated/approved preset values |
| Types | Hand-maintained `types.ts` mirroring Pydantic models + contract tests | Generated TypeScript from OpenAPI in CI |
| Settings metadata source | Curated `FIELD_META` map in `settings_schema.py`, coverage enforced by test | Field descriptions/metadata owned by typed config schema |
| Multi-run profile overlay | Metrics + per-run Profile tabs; compare states overlay deferred when inputs match | Synced multi-run profile overlay |

### Deferred / not implemented in prototype

- Trajectory animation playback/export; local-step and per-device multi-GPU progress; LR sweep
  diagnostics (all blocked by current `Reporter` protocol surface — see maintainer questions).
- Legacy `GALLOP_results/<date>/*.zip` folder reader (Archives lists run snapshots only).
- Remote-mode token authentication / one-time URL for non-loopback binding.
- Queue reordering, browser Notification API, command palette, density toggle, visual
  regression / axe / Playwright E2E suites (screenshots were inspected manually via headless
  Firefox).
- Packaging into wheel/sdist/`gallop-ui` entry point; Windows launcher verification;
  retention policy; mobile-first layouts (desktop-first per plan non-goals).
- `UIState` removal from `gallop.config` (kept untouched; prototype only uses it for legacy
  import migration).

### Known prototype limitations

- Every run snapshots explicit settings; environment `GALLOP_*` overrides are listed in
  Diagnostics but are not applied to draft defaults (the packaged `Default.json` is the
  canonical default and env overrides are reported read-only).
- Upload size cap is 50 MB per file.
- Raw worker stdout/stderr is captured to `worker_output.log`; the live log is composed from
  structured bridge/supervisor events.
- The prototype stores run snapshots in-process for active runs; on restart they are marked
  `Interrupted` and preserved for inspection/duplication.
- Frontend JS bundle: ~141 KB gzipped (excluding the optional vendored 3Dmol asset loaded on
  Results); CSS ~11 KB gzipped.

---

## 7. Decisions / questions for the maintainer

1. **Preset policy:** `Quick trial` and `Memory-friendly check` are explicitly illustrative.
   Which built-in presets and exact scientific values should be approved/versioned?
2. **Reporter protocol extension:** to move beyond iteration-granular progress, the plan's
   local-progress and LR-sweep monitor elements need optional callbacks/events from `Runner`
   (e.g. local progress, LR sweep samples, cooperative stop flag checked inside local
   optimisation). The prototype deliberately does not modify `Runner`; adding those would
   unlock real local progress, LR curve, and faster cancellation without supervisor termination.
3. **Settings metadata ownership:** should field labels/descriptions/units/levels move into
   `gallop.config` (or a package-owned metadata file) so UI help/defaults cannot drift from
   the Pydantic model? The prototype currently keeps them in a curated backend map with a
   coverage test.
4. **Legacy settings / `UIState`:** prototype migrates legacy `run_settings + ui_state`
   documents with preview and converts string restraints to typed restraints. Confirm whether
   permanent legacy import is required or a clean rejection after migration is preferred.
5. **Remote access policy:** confirm whether non-loopback binding requires a token/one-time URL
   (recommended in the plan) or should remain tunnel-only for the first release.
6. **Structure/DoF convention:** displayed DoF follows the existing app (subtracting one
   redundant rotation DoF when rotation DoF = 4; Famotidine shows 13, Verapamil 22) while
   `Crystal.total_degrees_of_freedom` remains 14/23. Confirm this display convention should be
   carried forward or unified.
7. **3D viewer / animation:** confirm retaining vendored 3Dmol.js (offline, ~538 KB) and
   whether `py3dmol` standalone HTML export should be replaced by the vendored viewer.

---

## 8. Files outside `prototype/ui/`

None. `git status` on branch `prototype/ui-redesign` shows only additions under
`prototype/ui/`; the existing package, Streamlit app, tests, plans and build files are
untouched.
