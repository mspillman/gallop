# GALLOP Prototype UI — Improvements Plan

Status: proposed, no implementation started
Date: 2026-05
Inputs: `plans/ui_redesign_plan.md` (original design), user testing feedback, three read-only audits (plan parity, workflow/restraints/workspace, results/plots/progress).

## 1. Goals

1. Restore the live feedback loop from the Streamlit UI: local-optimisation progress, live swarm/profile/best-structure updates, and interactive results plots.
2. Reduce setup friction: upload → one-click solve with defaults; keep the wizard for users who want to inspect/tweak.
3. Make restraints intuitive: atom picking in a live rotatable 3D viewer (while keeping GALLOP's permissive atom ordering and angle/torsion definitions).
4. Remove dead/confusing UI: torsion shadowing, example prompts on every page, pointless swarm table, stale "Runner doesn't support X" messages.
5. Move workspace storage to a sensible per-user location on each platform, with migration of existing prototype data.
6. Add `log(sum χ²)` and `log(mean χ²)` loss options end-to-end for profile/inner-optimisation experiments.
7. Correct documentation and parity claims that overstated what was delivered.

## 2. Non-goals for this pass

- No changes to the scientific model or optimiser algorithm (except the additive loss options, which are opt-in; default remains `sum`).
- No replacement of 3Dmol with Mol*/NGL now. Keep 3Dmol (offline, vendored, interactive); fix its lifecycle and add picking. Mol*/NGL is scoped as future work only if trajectory playback becomes a priority.
- No legacy `GALLOP_results` reader, remote auth, multi-GPU progress callbacks in core, or trajectory animation (documented follow-ups; multi-GPU local progress needs a core `MultiGpuBackend.minimise` signature change and is explicitly out of scope).
- No default changes to `Default.json`; packaged defaults stay authoritative.
- No run-history redesign: only keep it working; the only allowed touch is pausing idle polling in RunMonitor/Runs (WS-A/WS-D may include as small fixes, history feature additions are follow-ups).

## 3. Shared contracts (defined in Phase 0, frozen afterwards)

All cross-workstream additions to shared contract files (`prototype/ui/backend/models.py`, `prototype/ui/frontend/src/types.ts`) are made in Phase 0 so parallel streams do not edit these files.

### 3.1 Local progress

SSE event (transient, emitted by worker, forwarded by supervisor/SSE; not persisted per event):

```json
{
  "type": "local.progress",
  "phase": "optimise | learning_rate",
  "run_index": 3,
  "local_iteration": 12,
  "local_total_iterations": 100,
  "min_chisqd": 56.24,
  "elapsed_seconds": 41.2
}
```

Throttling: emit at most ~5 events/second plus the final local step of each outer iteration. `run_index` and `phase` are tracked from the latest `progress` event/phase context.

Persisted snapshot field (`RunSnapshot`, optional):

```json
"local_progress": {
  "phase": "optimise",
  "run_index": 3,
  "local_iteration": 12,
  "local_total_iterations": 100,
  "min_chisqd": 56.24,
  "updated_at": "..."
}
```

### 3.2 Learning-rate sweep

Persisted snapshot field (`RunSnapshot`, optional):

```json
"learning_rate": {
  "trial_values": [0.001, 0.005, 0.01],
  "losses": [120.1, 80.3, 95.2],
  "multiplication_factor": 5.0,
  "learning_rate": 0.005
}
```

Event `learning_rate.completed` includes the same payload. UI shows raw and normalised (loss/min loss) curves with the selected point marked.

### 3.3 Structure preview (for restraint picking)

Extend `POST /api/v1/workspaces/{id}/validate` response `ValidationResult.structure.preview` (optional; absent when parse failed):

```json
"preview": {
  "ignore_h": true,
  "labels_unique": true,
  "fragments": [
    {
      "fragment_index": 0,
      "filename": "FOGVIG03_1.zmatrix",
      "atoms": [
        {
          "serial": 1,
          "local_index": 0,
          "label": "C1",
          "element": "C",
          "is_hydrogen": false,
          "x": 0.0, "y": 0.0, "z": 0.0,
          "in_no_h_model": true
        }
      ],
      "bonds": [[1, 2], [2, 3]]
    }
  ]
}
```

Coordinates come from parsed fragment initial Cartesian coordinates (`read_fragment`, full and no-H models as appropriate). No symmetry expansion, no unit cell placement, no optimisation.

### 3.4 Loss options

Canonical `Loss` enum (`src/gallop/config/settings.py`) and `get_loss` (`src/gallop/optim/local/losses.py`) gain:

| Value | Formula (with weighted restraint penalty) | UI label |
|---|---|---|
| `log_sum` | `log(sum(chisqd + weighted_penalty))` | Log sum χ² |
| `log_mean` | `log(mean(chisqd + weighted_penalty))` | Log mean χ² |

Apply a numerical floor (`clamp_min(1e-12)`) before `log` to avoid `log(0)`. Existing `sum`, `sse`, `xlogx` unchanged. Add both values to `FIELD_META["optimiser.loss"]["options"]`.

## 4. Phase 0 — Shared contracts and small shared cleanups (single agent/lead, must land before parallel streams)

Touches files that later streams would otherwise collide on.

Deliverables:

1. **Backend contract models** (`prototype/ui/backend/models.py`): add typed models for local progress, learning-rate result and structure preview (`StructurePreview`, `PreviewFragment`, `PreviewAtom`, `LocalProgress`, `LearningRateResult`), attached optionally to `RunSnapshot` / `ValidationResult`/`StructureSummary`.
2. **Frontend contract types** (`prototype/ui/frontend/src/types.ts`): mirror the same shapes, plus `RunSnapshot.local_progress`, `RunSnapshot.learning_rate`, and `StructureSummary.preview`.
3. **Loss options in core + schema**:
   - Add `LOG_SUM = "log_sum"`, `LOG_MEAN = "log_mean"` to `Loss`.
   - Implement both in `get_loss`; add/clamp semantics.
   - Add options and friendly labels to `prototype/ui/backend/settings_schema.py` (`optimiser.loss`).
   - Unit tests in `tests/optim/test_schedules.py` (values/gradients, plus existing parametrised lists that enumerate losses).
4. **Remove torsion shadowing**:
   - Frontend: remove Advanced controls in `SettingsStep.tsx`, Help description in `Help.tsx`, monitor empty-state mention in `RunMonitor.tsx`; keep `utils.ts` label mapping so old events still render.
   - Backend: remove `FIELD_META` entries from `settings_schema.py`; remove validation warning in `validation.py`; stop emitting marker in `job_worker.py`.
   - Keep `RunSettings` fields and `Default.json` keys for compatibility (hidden defaults); do not break saved documents.
   - Update README/PARITY wording only where it directly mentions shadowing; full docs sync happens at integration.
5. **Test harness note**: run existing core loss tests + backend tests before hand-off.

Verification for Phase 0: `pytest prototype/ui/tests -q`, relevant `pytest tests/optim -q`, `npm run typecheck` in `prototype/ui/frontend`.

## 5. Parallel workstreams (Phase 1)

Each workstream is independent once Phase 0 has landed. Work in separate branches/worktrees; ownership is exclusive for listed files. Do not edit files owned by another stream. Add new CSS in new component-scoped files to avoid `styles.css` conflicts (`styles.css` is owned by WS-C).

### WS-A — Live run bridge, learning-rate persistence and workspace defaults (Backend)

**Owns:** `prototype/ui/backend/job_worker.py`, `runs.py`, `workspace.py`, `server.py`, `capabilities.py`, `prototype/ui/tests/test_api.py`, `prototype/ui/scripts/smoke.py`.

**Deliverables**

1. **Worker reporter hooks**
   - Implement `Reporter.local_progress(iteration, total_iterations, min_chisqd)` in `job_worker.py`. Determine outer `run_index` and phase from the latest `progress(update)` event; distinguish `learning_rate` phase. Throttle to ~5 Hz plus final step.
   - Implement `Reporter.learning_rate(search)` storing `trial_values`, `losses`, `multiplication_factor`, `learning_rate`; emit `learning_rate.completed` with the full payload (currently delayed/partial).
2. **Supervisor/SSE**
   - Handle `local.progress` on the non-terminal path: update in-memory snapshot fields and forward over SSE, but **do not** persist a full snapshot or append to `events.jsonl` per local event; persist only at `iteration.completed`/terminal. Ensure late/reconnecting SSE clients receive current snapshot with `local_progress`.
   - Persist `learning_rate` payload in snapshot at completion; expose via `GET /runs/{id}`.
3. **Capabilities and false claims**
   - Update `capabilities.py` (`local_progress_streaming`, `lr_sweep_curve`) to `True`; update `tests/test_api.py:33` assertions; remove any stale "Runner lacks callback" text in backend/README paths owned here. (Frontend banner text belongs to WS-C/WS-D.)
4. **Workspace default location and migration**
   - Add `default_workspace_root()` helper in `workspace.py`:
     - explicit `--workspace-root` > `GALLOP_UI_WORKSPACE_ROOT` > platform default.
     - Windows: `%USERPROFILE%\Documents\gallop` (fallback `~/Documents/gallop`).
     - macOS: `~/Documents/gallop`.
     - Linux/other: `~/Documents/gallop` if `$XDG_DOCUMENTS_DIR`/directory exists, else `~/gallop`.
   - Wire `server.py` startup/help to use it; keep `workspace_root` creation and default workspace.
   - Detect legacy `prototype/ui/var/workspaces` on first boot (and old Streamlit `user_settings` dir) and surface a non-blocking notice/one-time import path; do not silently orphan data. Add tests for path selection (monkeypatched platform/home) and explicit override precedence.
5. **Tests**: local progress throttling/SSE, learning-rate persistence, workspace defaults/precedence, capabilities.

**Acceptance criteria**

- During a single-GPU run, `GET /runs/{id}` and SSE show increasing `local_iteration` and live `min_chisqd` within the throttle interval; old snapshots still load.
- After a run with learning-rate search enabled, snapshot contains full `trial_values`/`losses` and selected values.
- Existing configured roots still work; fresh install chooses the platform default; explicit override unchanged.
- `pytest prototype/ui/tests -q` passes; smoke script passes.

### WS-B — Setup workflow, examples and quick-solve (Frontend)

**Owns:** `prototype/ui/frontend/src/screens/Start.tsx`, `Setup.tsx`, `state.tsx`, `screens/setup/DataStep.tsx`, `SettingsStep.tsx`, `ReviewStep.tsx`, `ReadinessRail.tsx`, `screens/Library.tsx`, `App.tsx`, `router.tsx`.

**Deliverables**

1. **One-click solve with defaults**
   - Add `quickSolve(exampleId | currentDraft)` in `state.tsx`: after validation is ready, call existing `api.launchRun(workspaceId, false, draft)` (server already re-validates/snapshots). Add buttons:
     - "Solve with defaults" on Start's example cards (loads example then launches).
     - "Launch with defaults" in the readiness rail on any setup step when `validation.ready` and no blocking issues (with a small confirmation showing unchanged defaults if files were uploaded).
   - Extend `Ctrl/Cmd+Enter` (launch shortcut) from Review-only to all setup steps.
2. **Examples only on Start**
   - Make Start the single entry point with one examples section/walkthrough; remove the duplicate hero/onboarding example CTAs.
   - Remove the "Use example" strip from `DataStep.tsx`; replace empty state with a quiet link to Start.
   - In `Library.tsx`, make examples metadata-only (link to Start) or otherwise non-mutating.
   - Guard `loadExample`/example load with a confirmation when the current draft has files or non-default settings/restraints (no silent overwrite).
3. **Wizard friction cleanup**
   - Remove duplicate Continue buttons so each step has exactly one primary next action (choose footer or readiness rail, remove the other).
   - Fix "New run": reset the draft (use existing `resetDraft()` in `state.tsx`) with confirmation when a draft has content; stop mislabeling the Start CTA as "Open setup" without reset semantics.
   - Keep the four-step wizard for users who want to inspect settings; no default values change.
4. **Tests**: frontend unit/component tests for quick-solve handler (mocked API), example overwrite guard, draft reset.

**Acceptance criteria**

- From Start, example → "Solve with defaults" launches a run without visiting Setup; upload → launch with defaults is possible via readiness rail (≤2 clicks after upload).
- No example load can silently destroy existing draft content.
- No duplicate Continue CTA.
- `npm run typecheck` and `npm test` pass.

### WS-C — Interactive results charts, learning-rate chart and results polish (Frontend)

**Owns:** `prototype/ui/frontend/src/components/Charts.tsx`, `screens/Results.tsx`, `package.json`, `package-lock.json`, `styles.css`, chart-related tests.

**Deliverables**

1. **Interactive chart foundation**
   - Adopt ECharts (modular imports, bundled offline via Vite; preferred) or uPlot + canvas scatter if bundle size becomes an issue. Do not use CDN.
   - Wrap in reusable React components with resize handling and accessible fallbacks.
2. **Swarm plot**
   - Fix log-scale tick bug: compute ticks in log space, pad in log space, correct formatting.
   - Add hover readout/tooltip (particle, sub-swarm, χ²), zoom/pan/reset, log toggle.
   - Remove raw-point "Show table" (keep JSON download; optionally compact per-swarm stats, not a 600-row table).
3. **Profile plot**
   - Interactive linked observed/calculated + residual panels: zoom/pan/reset, shared crosshair, tooltip (2θ, observed, calculated, residual), optional legend/series toggles.
   - Keep JSON/CSV download; remove the truncated table or replace with cursor readout.
4. **Learning-rate sweep card**
   - Replace the stale "not emitted by Runner" banner with a chart of raw and normalised sweep losses from the WS-A snapshot `learning_rate` data, selected point marked.
5. **Results live behavior and viewer toolbar**
   - Add "follow latest" for active runs: when new iteration data arrives, refresh the selected latest series/structure without resetting to blank on every poll; cache series by index.
   - Viewer toolbar: fullscreen, snapshot PNG (from canvas if feasible), keep Hide-H/cell/style/reset; persist Hide-H preference locally. (Viewer component lifecycle/picking is WS-E; coordinate props via Phase 0 contract.)
6. **Docs/tests**: component tests for log tick generation and data transforms.

**Acceptance criteria**

- Swarm and profile plots support zoom/hover/pan; log scale shows sensible ticks.
- Swarm table is gone; charts render downsampled payloads smoothly.
- LR sweep renders from persisted data with selected point highlighted.
- Offline build (`npm run build`) contains all chart assets; no network requests at runtime.

### WS-D — Live monitor, live plots and performance (Frontend)

**Owns:** `prototype/ui/frontend/src/screens/RunMonitor.tsx`, new live-plot components (`components/LivePlots.tsx` or similar), `utils.ts` if needed.

**Deliverables**

1. **Local progress + LR progress UI**
   - Handle `local.progress` SSE events directly (no full snapshot fetch): show inner local-step bar, `local_iteration / local_total_iterations`, live `min_chisqd`; differentiate learning-rate trial progress.
   - Remove hardcoded "Local-step progress: iteration grain" disclaimer; keep an honest note only for multi-GPU (not supported in core yet).
2. **Live plots during run**
   - On `iteration.completed`/series growth, fetch existing endpoints: latest swarm (`getSwarmSeries`), profile for DASH (`getProfileSeries`), best structure CIF (`getStructure`). Show compact live cards/tabs with caching by index, in-flight cancellation, and keep previous images while loading.
   - Make live structure card use the WS-E updated `StructureViewer` (do not recreate on every update).
3. **Performance**
   - Isolate the 500 ms elapsed clock into a child component to avoid whole-screen re-renders.
   - Memoize chart data/geometry; coalesce SSE-triggered snapshot refreshes; clear polling timer when SSE reconnects; cap log DOM (ring buffer / last N lines); avoid clearing plots to skeletons on every poll.
4. **Copy cleanup**: remove torsion-shadowing mention from empty state if not already done in Phase 0; update any stale local-progress text.

**Acceptance criteria**

- During a run, local-step progress and latest swarm/profile/structure update live without manual refresh.
- SSE reconnect stops polling; monitor remains responsive on a long run (log cap, no 2 Hz full-screen re-render).
- No stale disclaimer text; `npm run typecheck`/`npm test` pass.

### WS-E — Restraint viewer picking and structure preview (Backend validation + Frontend viewer/editor)

**Owns:** `prototype/ui/backend/validation.py`, `models.py` (only if Phase 0 contract needed extension; otherwise frozen), `prototype/ui/frontend/src/components/StructureViewer.tsx`, new `components/RestraintPicker.tsx`, `screens/setup/RestraintEditor.tsx`, `screens/setup/StructureStep.tsx`, new component CSS (e.g. `restraint-picker.css`).

**Deliverables**

1. **Backend preview**
   - Extend `POST /validate` to populate `ValidationResult.structure.preview` from parsed fragments using `read_fragment` initial coordinates (full and no-H models), labels, elements, bonds, fragment index/filename, H flag, `in_no_h_model`, label uniqueness. Handle parse errors by omitting preview.
   - Do not add connectivity/proper-torsion validation; atom ordering remains permissive as in `Crystal.add_restraint`.
2. **StructureViewer refactor**
   - Mount viewer once; update model/style/unit-cell/theme without recreating the WebGL context or resetting the camera; support new CIF updates without `zoomTo` except first load/reset.
   - Add picking props from Phase 0 contract: clickable atoms (`setClickable`), hover highlight, labels, selected serials; use non-assembly/no-duplicate model for picking; keep backward compatibility with existing Results/Compare props (`cif`, `showCell`, `styleMode`, `theme`, `resetSignal`).
   - Provide accessible atom list/table fallback with keyboard selection when picking.
3. **Restraint editor**
   - Add "Pick from viewer" mode per restraint row: click atoms in order, show numbered atom slots/chips for the required count (distance 2, angle/torsion 4), clear picks, switch rows without losing picks.
   - Auto-fill target value from picked geometry as an editable convenience (distance in Å, angle/torsion in degrees) without enforcing proper torsions.
   - Preserve `zm1..zm4` in row state and `commit` (currently stripped); when picking/fragments are ambiguous, emit consistent label + zm selectors. Grey out H atoms when `ignore_h`/no-H effective and surface backend errors inline.
   - Keep label text inputs/datalist as fallback, synced with viewer selection.
4. **Tests**: backend preview payload test against packaged example; component tests for picker selection ordering/H disabling (mocked 3Dmol).

**Acceptance criteria**

- User can author distance/angle/torsion restraints entirely by clicking atoms in the 3D viewer; arbitrary ordered atoms accepted; picked values auto-fill; saved restraints round-trip without dropping `zm` fields.
- Viewer style/cell toggles do not reset camera; new CIF updates update in place; Results/Compare still work.
- `pytest prototype/ui/tests -q`, `npm run typecheck`, `npm test` pass.

## 6. File ownership matrix (Phase 1)

| Path | Owner |
|---|---|
| `prototype/ui/backend/job_worker.py`, `runs.py`, `workspace.py`, `server.py`, `capabilities.py` | WS-A |
| `prototype/ui/backend/validation.py` | WS-E |
| `prototype/ui/backend/models.py`, `settings_schema.py` | Phase 0 (frozen; additions via lead) |
| `prototype/ui/tests/test_api.py` | WS-A |
| `prototype/ui/frontend/src/types.ts`, `api.ts` | Phase 0 (frozen) |
| `Start.tsx`, `Setup.tsx`, `state.tsx`, `screens/setup/DataStep.tsx`, `SettingsStep.tsx`, `ReviewStep.tsx`, `ReadinessRail.tsx`, `screens/Library.tsx`, `App.tsx`, `router.tsx` | WS-B |
| `components/Charts.tsx`, `screens/Results.tsx`, `styles.css`, `package.json`, `package-lock.json` | WS-C |
| `screens/RunMonitor.tsx`, `components/LivePlots.tsx`, `utils.ts` | WS-D |
| `components/StructureViewer.tsx`, `components/RestraintPicker.tsx`, `screens/setup/RestraintEditor.tsx`, `screens/setup/StructureStep.tsx`, `restraint-picker.css` | WS-E |
| `README.md`, `PARITY_CHECKLIST.md` | Integration pass (each stream supplies notes) |

Notes:
- If a stream needs a contract change, raise it to the lead rather than editing frozen files; Phase 0 can be amended before forks.
- Each stream adds its own tests and keeps changes limited to owned files; commit early and merge sequentially (suggested order: Phase 0 → WS-A → WS-E → WS-C → WS-B → WS-D, though any order works due to contract freeze).

## 7. Integration and verification

After all streams merge:

1. Backend/core tests: `pytest prototype/ui/tests -q`, relevant `pytest tests/optim -q`.
2. Frontend: `cd prototype/ui/frontend && npm run typecheck && npm test && npm run build`.
3. Smoke: `python prototype/ui/scripts/smoke.py` (real runner tiny run) and verify local progress/learning-rate fields.
4. Manual acceptance walkthrough:
   - Start → example → Solve with defaults → monitor shows local progress, live plots, results open while running.
   - Upload DASH files → Launch with defaults from readiness rail.
   - Author restraints by picking atoms in viewer, save, validate, see no torsion shadowing fields.
   - Results: interactive swarm/profile/zoom/hover/log ticks; no swarm table; LR sweep renders.
   - Workspace default path correct on this OS; existing legacy data detected.
   - Loss dropdown includes Log sum χ² / Log mean χ² and a short profile test run completes.
5. Update `README.md` and `PARITY_CHECKLIST.md` to reflect true statuses (implemented hooks, charts, workspace default, torsion-shadowing removal, loss options, remaining deferred items such as animation, legacy reader, multi-GPU local progress).

## 8. Risks / rollbacks

- **Chart library bundle size/offline**: use ECharts modular imports or uPlot; verify `npm run build` has no external requests; if bundle too large, fall back to uPlot+canvas.
- **Viewer regression**: WS-E must keep existing `StructureViewer` props backward compatible; test Results and Compare after refactor.
- **SSE event flood**: local progress must be throttled and not persisted per event; if issues, drop transient events from disk entirely (already planned) and keep snapshot updates every N seconds.
- **Workspace path change orphaning data**: legacy root detection + explicit override/env; never move/delete old data automatically.
- **Loss option numerics**: clamp before log; default `sum` untouched; add gradient tests for log options to avoid NaN.
