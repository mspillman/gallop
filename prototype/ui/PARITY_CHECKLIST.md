# Prototype → Plan Parity Checklist

A compact mapping of `plans/ui_redesign_plan.md` capabilities to the prototype. Status:
**Done** = works end-to-end in the prototype; **Partial** = represented/validated with a
documented limitation; **Deferred** = not in this vertical slice.

## Operating model and workflows

| Plan item | Status | Where / notes |
|---|---|---|
| Workspace with uploads, draft, runs, artifacts; platform user default; nothing in CWD | Done | `backend/workspace.py`, `backend/runs.py`; platform default under `~/Documents/gallop` (or `~/gallop`); verified by smoke test |
| Workspace switcher/create; library root for presets/docs | Done | Header switcher + modal; Library |
| Draft persisted server-side, debounced saves, conflict detection | Done | `PUT /workspaces/{id}/draft` with `expected_version`; banner with reload/keep-local |
| Four-step Setup (Data → Structure → Settings → Review & Launch) | Done | `screens/Setup.tsx` + step components |
| Readiness rail with live parse facts, issues, planned run | Done | `ReadinessRail.tsx`, `POST /validate` |
| Packaged examples (Famotidine, Verapamil) | Done | Repo-owned only; `.sdi/.hcv/.pik/.tic/.dsl/.zmatrix` staged |
| DASH uploads + profile χ²/step | Done | Real parse/run verified with Famotidine example |
| GSAS-II `.gpx` pickle warning + acknowledgement | Done | Inline trust notice + Review ack gates parsing/launch |
| TOPAS/SHELX file roles and validation | Partial | Cards/roles/parser wiring; not exercised with external datasets |
| Structure summary (cell, SG/setting, reflections, resolution, DoF, fragments) | Done | Parse-only `Crystal` preview; same parsers as Runner |
| H-torsion conflict explicit choice + provenance | Done | Structure card `include_h` / `cancel`; override recorded |
| Structured restraints (distance/angle/torsion, labels, units, weight type) | Done | `RestraintEditor.tsx` + 3D atom picker (`RestraintPicker.tsx`, `StructureViewer.tsx`); typed entries, ZM selectors preserved, row issues |
| All `RunSettings` fields reachable in Standard/Advanced/Expert | Done | Metadata coverage test; Expert PSO + backend cards |
| "Changed from default" markers, section reset, diff drawer | Done | Settings + Review diff drawer |
| Presets with diff preview, apply/undo, export, user save/delete | Done | Illustrative values flagged; maintainer approval open |
| Settings documents + import diff + legacy migration preview | Done | Library; field-level apply; legacy strings → typed restraints |
| Review & Launch / Add to queue / blockers disabled | Done | `ReviewStep.tsx`, readiness rail |
| Real supervised worker invoking `Runner` unchanged | Done | `job_worker.py`; no duplicated PSO/LO loop |
| Live phase/iteration progress, best χ², ETA, warnings, markers | Done | SSE + monitor; event markers from settings |
| Local-step progress | Done | Throttled `local.progress` SSE events; live local-step bar and min χ² (single-device; multi-GPU remains iteration-grain) |
| Learning-rate phase + selected rate | Done | Live trial progress; full sweep values/losses persisted and rendered in Results |
| Multi-GPU split UI, validation, preview, aggregate messaging | Partial | UI/validation/preview done; no live ≥2 GPU run on this host |
| Cancellation (queued immediate, active cooperative + grace) | Done | Event checked at iteration boundary; 5 s process-terminate fallback |
| Queue (one active, position, cancel) | Done | Reordering deferred |
| Run history, filters, delete/rerun/duplicate | Done | `Runs.tsx`; persisted snapshots |
| Interrupted recovery on restart | Done | Startup scan marks stale runs; preserved artifacts |
| OOM/error panel with recovery + duplicate with reduced load | Done | Monitor error card; reduced draft prefill |
| Backend fallback warning + provenance | Done | Warnings banners; requested vs resolved metadata |
| Results structure viewer (unit cell, H toggle, style, CIF) | Done | Vendored 3Dmol.js with in-place updates; fullscreen/snapshot; WebGL fallback panel; accessible summary |
| Convergence chart (best χ², markers, log Y, table, CSV) | Done | SVG chart; click-to-select iteration |
| Swarm distribution by sub-swarm, sampling, percentiles, interactive chart | Done | ECharts strip plot with zoom/hover/log ticks; downsampled series JSON; raw-point table removed |
| DASH profile + residual + stats + interactive chart | Done | ECharts linked observed/calculated/residual with shared zoom/crosshair; DASH-only unavailable state |
| Iteration table + per-iteration CIF downloads | Done | Iterations tab |
| Artifacts: best CIF, per-iter CIFs, archive ZIP, settings/request/manifest/log/series | Done | HTTP downloads; server-side allowlist |
| Provenance drawer (inputs/hashes, snapshots, metadata, warnings, raw error) | Done | Results + Monitor panels |
| Compare 2–4 runs (metrics, settings diff, convergence, structures, compatibility) | Done | Profile overlay deferred; per-run profiles available |
| Library (presets, settings docs, examples, archives) | Done | Legacy `GALLOP_results` reader deferred |
| Help & Docs (quickstart, data prep, restraints, settings reference, results, troubleshooting, diagnostics) | Done | Searchable schema reference; copy diagnostics |
| Keyboard shortcuts (`?`, Esc, Alt+←/→, Ctrl/⌘+Enter) | Done | Overlay + Setup handlers; launch shortcut works from all setup steps |
| Dark theme, design tokens, reduced motion, focus management | Done | `styles.css` light/dark token sets |
| Presentation-only browser (no scientific compute/validation client-side) | Done | Server validates/parses; frontend renders issues |
| Configurable workspace root / loopback default | Done | `--workspace-root`, `--host/--port/--no-browser` |
| Remote token auth for non-loopback binding | Deferred | Warning printed; docs recommend SSH tunnel |
| Animation playback/export | Deferred | Flag passed through; placeholder warning in validation |
| Generated TypeScript types from OpenAPI | Deferred | Manual `types.ts` + Pydantic contract tests |
| Automated browser E2E / axe / visual regression | Deferred | Backend tests + frontend unit/component tests + live smoke; manual headless-Firefox screenshot review |

## Parity gate highlights (plan §9.2)

- **No CWD writes:** verified in smoke test (no `GALLOP_results` or settings JSON in repo root;
  worker `chdir`s into the run folder's `work/`; validation staging is under the workspace root).
- **No `pkill`/shell process matching:** cancellation uses a shared `multiprocessing.Event` and
  controlled `Process.terminate()` after grace; no shell commands are executed from requests.
- **Same scientific results:** tiny run output matches direct `Runner` invocation (best χ²
  1748.228, with-H 1766.177, profile χ² 622.10; see README §5 for exact smoke output).
- **Inputs snapshotted:** run inputs copied with hashes; duplicate/rerun use stored snapshots.
- **Blocking validation:** missing files, parse errors, H-torsion conflicts, invalid restraints
  and settings constraints, incapable explicit backends and invalid multi-GPU splits block
  Launch with field-addressable issues.
- **Accessibility checks:** semantic landmarks, skip link, focus trap/restore on overlays,
  labelled controls, text+icon status, table fallbacks, reduced-motion handling; automated
  axe/Playwright audit remains a follow-up before a parity gate.
