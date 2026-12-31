# GALLOP Browser UI Redesign — Product, Design and Operating-Model Plan

**Status:** Historical design proposal; an unmerged prototype exists on `prototype/ui-redesign` (`70e7a62`) awaiting maintainer testing/feedback (Streamlit remains the shipped UI). The implemented tuning snapshot contract is documented in `plans/throughput_autotuning_plan.md`: `settings.json` retains the requested settings and tuning modes, while effective resolved values live in `settings_summary` and `metadata.tuning`.
**Audience:** Maintainers, product/design, scientific users, and engineering contributors
**Scope:** Replace the Streamlit browser interface with a lightweight, attractive, maintainable browser application around the existing `Runner` API
**Basis:** Audited on branch `refactor` (v0.2.0 code head) and the near-final Streamlit-through-`Runner` lane (`lane/app-runner`, commit `a29b305`). The lane describes the intended current-app behaviour and is treated as the parity baseline where it differs from `refactor`.

---

## 0. Executive summary

GALLOP already has a clean, typed core and a single supported orchestration loop: `RunRequest` → `Runner.run()` → `Reporter` progress/completion callbacks → `RunResult` / `RunSummary`, with CIF and trajectory output owned by `gallop.io` and `gallop.report`. The browser layer is the weak link: it is a single Streamlit script that reruns on every widget change, writes temporary files into the process working directory, blocks on GPU work, hides expert settings in JSON, and offers no real job lifecycle, cancellation, history, comparison, or refresh-safe state.

This plan recommends a **thin local Python server around the existing Runner contract, serving a prebuilt single-page browser app**:

- **Backend:** FastAPI + Uvicorn (optional `ui` extra), with Pydantic request/response and event contracts, a small workspace store, and a supervised child process per run that calls `Runner` unchanged.
- **Frontend:** Vite + React + TypeScript SPA, built once in CI/release and shipped as static assets inside the package. No Node, no CDN, and no browser network requirement at runtime.
- **Visuals:** an original, restrained "scientific instrument" design system; vendored 3Dmol.js for structure viewing, lightweight uPlot/SVG components for dense convergence, profile, and swarm charts.
- **Operating model:** a four-step **Setup** flow (Data → Structure → Settings → Review & Launch), a real **Runs** workspace with live streaming progress, queue, cancellation and history, a **Results** analysis surface, a **Library** for presets and archives, and a built-in **Help** area.
- **Migration:** achieve feature parity behind a hard parity gate, then make a **clean break** and remove Streamlit rather than shipping two UIs indefinitely.

The result should be lighter to install and start than the Streamlit stack, dramatically clearer for occasional users, genuinely powerful for expert and multi-GPU users, and substantially cheaper to maintain and test.

---

## 1. Vision, goals, non-goals and success metrics

### 1.1 Vision

> Make GALLOP feel like a precision scientific instrument in the browser: prepare inputs with confidence, see exactly what will run before launching, watch the solve live without holding the interface hostage, and leave with a reproducible structure and a complete audit trail.

The interface should make the scientific workflow legible in three layers:

1. **The obvious layer** — load data and fragments, choose a run plan, press Launch.
2. **The transparent layer** — see the unit cell, space group, degrees of freedom, resolved device/backend, validation issues, and what outputs will be produced.
3. **The expert layer** — reach every scientific control currently available (and the backend/PSO controls currently reachable only through settings JSON or environment variables) without cluttering the default path.

### 1.2 Why replace Streamlit

| Current constraint | Consequence | What the new app changes |
|---|---|---|
| Full-script rerun on every widget interaction | Laggy forms, fragile widget state, surprising cross-widget side effects | Explicit client state + server-side draft; only affected components update |
| One monolithic sidebar with nested expanders and tabs | 25+ settings in one column; advanced options buried or invisible | Staged Setup flow, cards, presets, "changed from default" summaries, expert drawer |
| Execution blocks the script thread | No true background run, no cancel, no reconnect, no queue | Supervised server-side compute process with streaming events and cancellation |
| Session state lives only in Streamlit memory | Refresh or accidental tab close loses setup and live view | Workspace drafts and run records persisted server-side; deep links restore views |
| Uploads and outputs written to process CWD | Filename collisions, accidental deletion of user files, CWD pollution | Managed workspace with immutable run snapshots and provenance |
| Download link is a base64 ZIP embedded in page markup | Large pages, rebuilt link every iteration, awkward large-file downloads | Normal HTTP download endpoints and artifact browser |
| Settings and backend/PSO capability not exposed or discoverable | Experts edit JSON/env; novices cannot tell what will run | Schema-generated settings reference, advanced groups, resolved backend preview |
| Heavy optional UI stack (`streamlit`, `pandas`, `altair`, `matplotlib`, `mpld3`, `py3dmol`) | Install footprint and version pinning; UI tests tied to Streamlit widget APIs | Small runtime extra + prebuilt static bundle; standard browser component/API tests |
| No browser-level test strategy | Bugs like CWD cleanup, invalid device splits, and stale settings can hide | Contract tests, component tests, Playwright end-to-end, accessibility and visual checks |

### 1.3 Goals

**Product goals**

1. **Obvious first run** — a new user can open the app, pick a packaged example, accept defaults, launch, watch progress, and download a valid result without reading a manual.
2. **Confident setup** — blocking problems are caught inline before Launch (missing fragments, malformed restraints, impossible device split, invalid learning-rate schedule, incompatible H/restraint choice, incapable explicit backend).
3. **Visible scientific state** — data programme, unit cell, space group/setting, reflection count and resolution, degree-of-freedom table, resolved hardware/backend, and output plan are always inspectable before and during a run.
4. **Real run control** — live streaming progress, local-optimiser progress, learning-rate search feedback, event markers (global update, torsion-shadowing removal, randomise-worst), cancellation, restart/duplicate, queue, and persistent history.
5. **Trustworthy results** — structure viewer, convergence/swarm/profile/learning-rate plots, iteration table, download of best CIF, per-iteration CIFs, archive, animation, settings snapshot, and full provenance.
6. **Expert-capable** — all current controls plus previously JSON-only PSO representation flags and backend/compile controls, clearly grouped and explained.
7. **Full parity before retirement** — every current capability is either present at parity, deliberately improved, or explicitly dropped with rationale.

**Engineering/product goals**

1. **Lightweight** — UI extra is small; `import gallop` remains UI-free; the server starts quickly; static assets are offline and vendored.
2. **Single source of scientific truth** — the browser has no optimisation logic; the run loop exists only in `Runner`; validation is authoritative in the typed config/API boundary.
3. **Maintainable** — typed API/event contracts, generated TypeScript types, design tokens, component boundaries, and tests that do not depend on Streamlit internals.
4. **Portable** — Windows, Linux, and Anaconda environments; local workstation, SSH-tunnelled remote server, and notebook/cloud tunnel operation.
5. **Safe by default** — no submission of untrusted pickle files without a clear warning; no silent writes into the user's current directory; loopback binding by default; explicit confirmation for destructive actions.

### 1.4 Non-goals

- No changes to the GALLOP algorithm, numerical behaviour, default scientific values, space-group handling, or result definitions. Identical inputs and settings must produce equivalent results.
- No change to the role of DASH, GSAS-II, TOPAS, or SHELX as external data-preparation tools; the app prepares and validates their outputs, it does not replace them.
- No hosted multi-user SaaS, accounts, role-based access, or cloud compute orchestration in the MVP. The primary security model is single-user local/loopback or trusted remote tunnel.
- No mobile-first experience. Desktop-first responsive design; phone-sized screens are not a supported setup surface.
- No cloud-only or CDN-dependent assets; offline local use is a requirement.
- No desktop application framework (Electron/Tauri) in the MVP; a browser app launched by `gallop-ui` is sufficient. An optional app-window wrapper can be considered later.
- No new scientific features smuggled into the redesign (e.g. new restraint types, new optimisers, new sampling algorithms, resumable checkpoints) unless separately approved.
- No retention of Streamlit widget state hacks, `pkill`-style reset helpers, or CWD scratch-file protocols.

### 1.5 Target users and personas

| Persona | Context | Jobs to be done | Current pain | Design implications |
|---|---|---|---|---|
| **Dr. Priya — crystallographer / postdoc (primary)** | Local Windows or Linux workstation with one NVIDIA GPU; solves several structures a week; iterates on settings and restraints | Reuse good settings; run a quick check, then a longer production run; author restraints reliably; compare runs; download publication-ready CIFs | Sidebar hunting, lost settings on refresh, no cancel, slow feedback, unclear device/backend state | Presets, "changed from default", quick duplicate/restart, structured restraint editor, compare runs, provenance, download best CIF |
| **Sam — PhD researcher / occasional user (primary)** | Laptop with a modest GPU or CPU fallback; runs examples and a few real datasets; learns the method while using it | Follow an example, understand what χ²/profile/DoF mean, avoid breaking things, get a result file | Opaque settings, unexplained labels, errors that say "Reset GALLOP", no guidance after OOM | Guided Start, example cards, inline help/tooltips, advanced hidden behind explicit toggles, validation before launch, guided OOM recovery |
| **Alex — multi-GPU / power user (secondary)** | Workstation or lab server with two or more GPUs; cares about throughput, backend selection, PSO flags, reproducibility | Split particles across GPUs, use explicit backend settings when needed, tune PSO, script/repeat runs, audit what ran | Multi-GPU has no progress feedback; backend/PSO flags only in JSON/env; settings provenance is thin | Hardware/Expert settings, resolved-backend preview, per-GPU split validation, honest progress messaging, run metadata and replayable snapshot |
| **Rina — remote server user (secondary)** | Runs GALLOP on a lab Linux server or Colab/Kaggle instance via SSH tunnel or tunnel URL; browser is on her laptop | Upload files, monitor long runs remotely, download results, reconnect after laptop sleep | Streamlit session fragility; downloads embedded in page; unclear whether GPU is used | Server-first design, bind/port options, reconnectable SSE, normal HTTP downloads, system capability card, `--no-browser` and remote-mode docs |
| **Maintainer/contributor (internal)** | Adds settings, parsers, result views, presets; reviews PRs | Change one layer without breaking others; test without a GPU; keep install light | UI tightly coupled to Streamlit widgets and CWD; brittle AppTest assertions | Typed contracts, generated types, design system, contract/component/E2E tests, clear layer boundaries |

### 1.6 Success metrics

Targets are initial product goals to validate in Phase 0 and measure in Phases 2–5.

| Dimension | Metric | Target | How measured |
|---|---|---|---|
| **Parity** | Current controls/jobs/outputs represented or deliberately dropped | 100% of Appendix A rows resolved; 0 unexplained gaps | Parity matrix sign-off + parity checklist |
| **Scientific trust** | Same inputs/settings/seed produce equivalent outputs (best CIF, χ² values, profile statistics) | Within existing numerical contract/tolerances; no UI-induced differences | API/UI parity tests vs Runner and, during migration, old app where deterministic |
| **Time to first run** | New user, packaged example, launch to completed tiny run | ≤ 3 minutes from opening app with app already installed | Moderated walkthrough; Playwright scripted timing on reference machine |
| **Setup speed** | Prepared files → valid Launch | ≤ 5 primary interactions after upload, ≤ 2 minutes for an experienced user | Task analysis / usability test |
| **Error prevention** | Invalid setups blocked before compute starts | 100% of documented blocking rules caught inline; 0 launches with known blocking issues | Validation test matrix; sample of historical failure cases |
| **Recovery** | OOM/failed run leaves inputs intact with actionable next step | 100% of failure paths show cause, preserved inputs, and at least one concrete action; no global reset required | Error-state tests + manual review |
| **Cancel** | Cancel acknowledged immediately; compute releases device promptly | UI feedback < 1 s; process stopped within a few seconds (in-flight GPU kernel excepted); completed iterations preserved | E2E cancel test, timing logs |
| **Responsiveness** | UI interactive while a run streams; event display latency | Input/scroll remains responsive; progress updates visible within 500 ms; server throttles local progress | Frontend performance trace; API latency logs |
| **Startup** | Server ready and UI interactive locally | < 2 s warm start on reference laptop; < 1.5 s first meaningful paint on localhost | Startup timing test in CI/nightly |
| **Footprint** | UI extra and browser bundle weight | UI runtime extra smaller than current Streamlit stack; JS initial bundle ≤ 350 KB gzipped (excluding vendored 3D viewer loaded on Results); offline assets vendored | Dependency diff and bundle-size CI budget |
| **Maintainability** | UI logic confined to presentation/validation adapters | No scientific computation in UI; no duplicated run loop; no CWD side effects; strict typing covers UI server and frontend | Import-linter/architecture test; diff review; type checks |
| **Accessibility** | WCAG 2.2 AA on primary screens | 0 critical automated violations; complete keyboard path; contrast/focus/reduced-motion verified | axe automated checks + manual audit checklist |
| **Reliability** | Refresh/reconnect during active run restores state | Draft and run state survive refresh/tab close; active run reattaches or reports its terminal snapshot | E2E refresh/reconnect tests |
| **Satisfaction** | Task success and perceived clarity | ≥ 90% unassisted task success on top 5 tasks; average ease ≥ 4/5 in pilot | Small usability study with 5–8 target users |

---

## 2. Current-state audit and pain points

### 2.1 What the current app is

The Streamlit app is launched by the `gallop-ui` console entry point, which starts `streamlit run` on the packaged `app/streamlit/main.py`. It has two modes in the sidebar: **GALLOP** and **View previous results**. The app renders one long page with a wide sidebar of settings, a file-source section in the main area, a **Solve** button, and inline result panels updated during execution. The near-final lane routes execution through `Runner` with a `StreamlitReporter`, so the final behaviour is: build one `RunRequest` from UI state, construct the `Crystal`, apply UI restraints, optionally warm the GPU memory path, run the learning-rate search, execute `Runner.run()`, and render progress and outputs through the reporter.

The app is functionally capable but structurally limited. It is a single interactive script, not an application.

### 2.2 Complete current capability inventory

The following is everything the current app lets a user do, or does on their behalf. Exact line-by-line homes are in Appendix A.

#### A. Navigation and app shell
- Launch via `gallop-ui` / `run-gallop.bat`.
- Switch between **GALLOP** and **View previous results**.
- Disconnected, commented-out **Instructions** page and placeholder `help.md`; no working in-app help.
- Global **Reset GALLOP** button (clears session state and reruns the script).
- Centred page layout with a sidebar titled "Options".

#### B. Data and file source
- Choose **Upload files** or **Use examples**.
- Examples: **Famotidine form B** (one DASH `.sdi`, one Z-matrix) and **Verapamil hydrochloride** (one DASH `.sdi`, two Z-matrices).
- Choose Pawley/data programme: **DASH**, **GSAS-II**, **TOPAS (experimental)**, **SHELX (experimental)**.
- DASH upload accepts `.zmatrix`, `.sdi`, `.hcv`, `.tic`, `.dsl`, `.pik`, `.dbf`, `.json`.
- GSAS-II upload accepts `.zmatrix`, `.gpx`, `.json`, `.dbf` and displays a warning that `.gpx` is a pickle file.
- TOPAS upload accepts `.zmatrix`, `.out`, `.json`, `.dbf`.
- SHELX upload accepts `.zmatrix`, `.ins`, `.hkl`, `.cif`, `.json`, `.dbf`.
- DASH-only **Optimise using profile χ²** checkbox and **Profile step size**.
- **Remove uploaded files once no longer needed** checkbox (default on).
- **Load GALLOP settings from json** checkbox and a multi-select of all settings/UI-state fields to merge from an uploaded `.json` document.
- **Solve** button; if no Z-matrices are present, shows a message instead of running.
- Structure name auto-derived from the primary input filename (`sdi`/`gpx`/`out`/`cif`/`ins`); spaces replaced with underscores.
- Z-matrix hydrogen-torsion guard: if "Remove H atoms for speed" is on but a Z-matrix defines refinable torsions through hydrogens, prints a warning and silently turns H-inclusion back on, then adds the Z-matrix.

#### C. Settings (sidebar, load/save, general, local optimiser, PSO)
- **Load settings** form: choose `Default.json` or a user-saved document from the platform user-settings directory; **Load**; success/error messages.
- **Save settings** form: name field; appends `.json`; writes to the user-settings directory; success/error messages.
- Packaged read-only `user_settings/Default.json` defines defaults.
- **General** (tabs Standard/Optional):
  - Total number of GALLOP runs (`n_GALLOP_runs`).
  - Total number of iterations per run (`n_GALLOP_iters`).
  - Random seed (`-1` to randomise; non-negative integer to seed; note about CUDA non-determinism; actual seeding now happens in Runner at run start).
  - Save animation of best-particle trajectory during local optimisation (`animate_structure`, with slowness warning).
  - Optional crystal name (placeholder-derived if blank).
  - Data collection temperature in K (added to CIF if > 0).
- **Local Optimiser** (tabs Standard/Advanced):
  - Algorithm: Adam, DiffGrad, Yogi.
  - Local optimisation steps per GALLOP iteration (`n_LO_iters`).
  - Remove H atoms for speed (`ignore_H_atoms`).
  - Device selector: Auto, CPU, one entry per CUDA GPU with device name, and **Multiple GPUs** when >1 GPU exists. In multi-GPU mode: multi-select GPUs and per-GPU percentage of particles; error if percentages do not sum to 100%; warning that progress bars are unavailable in multi-GPU mode.
  - Include PO correction + comma-separated Miller indices for PO axis (invalid input shows "Invalid PO axis!").
  - Find learning rate; auto multiplication factor or manual factor; learning rate fallback/manual value.
  - Learning-rate schedule: 1cycle, sqrt, constant; cooldown iterations when 1cycle.
  - Loss function: sum, xlogx, sse.
  - Percentage of reflections to include.
  - Percentage correlation cutoff to ignore.
  - Include Debye-Waller factors in χ² calculations.
  - Reduce local-optimisation speed to improve GPU memory use (a one-particle warm-up evaluation before the run).
  - Torsion shadowing with Z' and shadowing iteration count.
  - Distance, angle, and torsion restraints: each group has an enable checkbox, a count number input, and comma-separated text rows:
    - Distance: `atom1,atom2,distance,weight` (4 fields).
    - Angle: `atom1,atom2,atom3,atom4,angle,weight` (6 fields).
    - Torsion: `atom1,atom2,atom3,atom4,torsion,weight` (6 fields).
  - Restraint weight type: min_chisqd, chisqd, constant.
- **Particle Swarm** (tabs Standard/Advanced):
  - Number of swarms; particles per swarm; live total-particles display.
  - Periodic all-swarm global update + frequency.
  - Periodically randomise worst-performing particles + percentage + frequency.
  - Advanced: c1 (social), c2 (cognitive), inertia type (ranked/random/constant), constant inertia or lower/upper bounds, limit velocity, maximum absolute velocity.
- **Not exposed as widgets but present in `RunSettings` and therefore in settings JSON/environment:**
  - PSO representation flags: `pso_representation` (angles/sincos), `pso_quat_correct`, `pso_haar_init`, `pso_asu`, `pso_perm`, `pso_clamp_frac`.
  - Backend settings: `backend`, `geometry_backend`, `intensities_backend`, `triton_block_s`, `allow_compile`, `compile_mode`.
  - Typed `optimiser.restraints` list (distinct from the UIState comma-string restraints; Runner applies `settings.restraints` at structure build, while the UI independently applies UIState restraints after Runner construction).
  - Environment variable overrides (`GALLOP_*`) loaded into `RunSettings`.

#### D. Structure, validation and information display
- Derive structure name, load data into `Crystal`, add Z-matrices, apply restraints.
- Display, after Solve is clicked, four collapsible tables:
  - GALLOP parameters used: swarms, particles/swarm, total particles, local optimiser, hardware.
  - Data: wavelength, reflection percentage, reflection count, data resolution, Pawley programme.
  - Unit cell: a, b, c, alpha, beta, gamma, volume, space group symbol.
  - Degrees of freedom: per Z-matrix file and total.
- Validation errors currently occur at Solve time: missing Z-matrices message, invalid restraint stops the app, invalid PO axis prints a message but may not update the setting, multi-GPU percentages error without preventing the rest of the form from proceeding, H-torsion guard overrides user choice.

#### E. Execution, learning-rate search and live monitoring
- Build a validated `RunRequest` and `Runner`, attach a Streamlit reporter, create the structure, apply UI restraints, optionally remove uploaded files, optionally run the memory warm-up, show info tables, prepare learning-rate search, run.
- Learning-rate search: status text, local progress bar, sweep plot (raw loss vs learning rate, normalised/rescaled plot with reference lines, approximate gradient line), writes discovered learning rate and optionally multiplication factor back into run settings.
- Write `<name>_GALLOP_Settings.json` into CWD at first iteration.
- Execute `n_GALLOP_runs` sequential independent GALLOP runs, each starting a new swarm/initial positions after the first.
- Per GALLOP iteration: show iteration text with scheduled-event hints (global update after this iter, removing torsion shadowing after this iter, randomising worst N%), run single-GPU/CPU or multi-GPU local minimisation, show local progress bar and minimum χ² (single device only), append iteration table row (best χ², time/min, reversed table), render plots and download link, update swarm, apply randomise-worst if scheduled, disable torsion shadowing at the configured iteration and add small internal random noise.
- Live output tabs per iteration: Swarms, View structure, View Profile.
  - Swarms: Altair interactive tick plot of particle χ² sorted/grouped by subswarm.
  - View structure: py3Dmol view of current best structure with full-cell assembly, unit cell, spheres/sticks, H atoms always hidden when `filter_structure_cif` is applied; if animation enabled, writes trajectory frames to a temporary HTML animation and shows the last frame; viewer fixed 600×400.
  - View Profile (DASH only): intensity χ², profile χ², ratio to Pawley χ², observed/calculated profile and normalised residual plot in an embedded HTML figure; non-DASH shows "profile plotting only supported with DASH".
- Error handling: detects native CUDA OOM or "out of memory" runtime errors and displays advice to "Reset GALLOP" and reduce particles/reflections/memory option, plus raw error; other runtime errors show "An unknown error occurred" plus raw error. Learning-rate and minimisation errors are displayed without propagating.
- Non-fatal Runner warnings (e.g. backend fallback note, multi-GPU fallback, H-torsion inclusion) are surfaced as Streamlit warnings.

#### F. Outputs, archives and previous results
- Per-iteration result CIFs written by the minimiser under `*_chisqd_*` filenames, then globbed into the archive and deleted.
- `<name>_GALLOP_Settings.json` written to CWD on first iteration, archived on first ZIP creation, then removed from CWD.
- Optional `plot_iter_<n>_both_anim.html` created and archived.
- `GALLOP_results/<YYYY-Mon-DD>/<name>_run_<n>_<HH-MM>_<swarms>_swarms_<particles>_particles_<optimiser>.zip` (spaces stripped) created in CWD; later iterations append to the same ZIP; a base64 data-URL download link labelled "CIFs for run N" is rendered each iteration.
- **View previous results**: sidebar date grouping by year-month/date, checkboxes selecting dates, list of ZIPs per date sorted newest-first with download links; lane hardens invalid date entries.
- No structured run history, no result preview from archives, no search, no delete/rename, no compare, no run log, no re-run.

### 2.3 Feature parity inventory (keep / improve / merge / drop / rationale)

| Capability area | Current state | Disposition | Rationale and new home |
|---|---|---|---|
| Launch command `gallop-ui` | Starts Streamlit subprocess | **Keep, improve** | Same command launches new server + browser (with `--no-browser`/host/port options) |
| App mode switch: solve vs view previous results | Sidebar radio | **Improve** | Replace with global navigation: Runs/Results and Library › Archives |
| In-app Help / Instructions | Dead, placeholder `help.md` | **Improve** | Build real Help & Docs screen; drop broken relative file read |
| Reset GALLOP | Clears session and reruns | **Merge / drop** | Replace with "Discard draft", "Reset section to defaults", "New run"; keep a safe "Clear workspace draft" with confirmation; no global reset nuke |
| Load/save settings documents | Sidebar forms; platform user dir; packaged Default | **Improve** | Library › Presets & Settings; save with diff, import preview, auto snapshot on every run |
| Upload / examples source choice | Radio + two hard-coded DASH examples | **Keep, improve** | Setup Data step with dropzone + example cards; extensible example catalogue |
| Data programmes DASH/GSAS/TOPAS/SHELX | Radio; per-program uploaders | **Keep, improve** | Program cards with required-file checklist; per-role upload slots and validation |
| All accepted file extensions and MDB `.dbf` | One multi-upload filtered by extension | **Keep, improve** | Role-aware ingestion, provenance, encoding validation; MDB explained |
| GSAS `.gpx` pickle warning | Text warning above uploader | **Keep, improve** | Inline security notice near the file role; no silent trust |
| DASH profile χ² + step | Checkbox + step input | **Keep, improve** | Visible in Data step for DASH; reflected in outputs/plots; other programmes show why unavailable |
| Remove uploaded temp files option | User checkbox; CWD deletion | **Drop as control** | Managed workspace uploads and run snapshots; retention cleaned automatically, user never manages CWD |
| Upload-and-merge settings JSON + field multiselect | Checkbox + huge flat multiselect applied at Solve | **Improve / merge** | Library import or Setup action with grouped diff and "apply selected groups"; never silently override at launch |
| Solve button | Single click; validation happens late | **Improve** | Review & Launch step with readiness panel; primary CTA only when unblocked |
| General: GALLOP runs, iterations, seed, animation, name, temperature | Sidebar fields | **Keep, improve** | Run plan + Structure identity cards; seed note/tooltip; animation under outputs with cost warning |
| Local optimiser standard + advanced controls | Sidebar expander tabs | **Keep, improve** | Run settings sections with progressive disclosure; all fields present |
| Device selection & multi-GPU split | Selectbox + multiselect + percentage inputs | **Keep, improve** | Hardware card with GPU inventory, split validation, fallback messaging, no misleading "progress bars" note |
| PO correction + axis | Checkbox + comma text | **Keep, improve** | Inline 3-index validation; structured Miller index input |
| Learning-rate find / auto mult / manual LR / schedule / cooldown / loss | Sidebar fields | **Keep, improve** | Learning-rate mode card; constraints inline; sweep shown as first-class phase and inspectable later |
| Reflection %, correlation cutoff, DW factors | Sidebar fields | **Keep, improve** | Calculation card with impact summary on reflection count |
| Memory-friendly warm-up ("reduce speed to improve GPU memory") | Checkbox with terse label | **Keep, improve** | Explain honest behaviour; integrate into OOM guidance and hardware card |
| Torsion shadowing (Z', shadow iterations) | Checkbox + number inputs | **Keep, improve** | Advanced optimiser section; event marker on run timeline |
| Restraints (distance, angle, torsion) | Enable + count + comma-separated rows; parsed on Solve | **Improve** | Structured restraint table editor, atom-label autocomplete, per-row validation, typed `Restraint` list |
| Restraint weight type | Selectbox | **Keep** | Restraints section |
| PSO standard controls | Sidebar fields | **Keep, improve** | PSO card; total particles live; warnings for very large plans |
| PSO representation flags (angles/sincos, quat, haar, ASU, PERM, clamp) | JSON/env only | **Improve (expose)** | Expert › PSO representation group, with explanations and reset-to-default |
| Backend/compile controls | JSON/env only | **Improve (expose)** | Hardware & Backend group with resolved-capability preview; auto default; explicit hard-error guidance |
| Env overrides `GALLOP_*` | Ambient env read into RunSettings | **Keep, document** | Diagnostics shows effective overrides; app never hides them |
| Structure summary tables (cell, data, DoF, parameters) | Post-Solve expanders | **Improve** | Live Structure step + Results summary/provenance; visible before launch |
| Structure name derivation + ZM sorting | Automatic | **Keep, improve** | Show derived name and slug before launch; editable |
| H-torsion ZM conflict | Warning + silent override | **Improve** | Explicit blocking choice: include H for this run, or cancel and regenerate ZM; record choice in provenance |
| Learning-rate search job and plot | Inline progress + matplotlib expander | **Keep, improve** | Streaming phase, progress, result card with interactive curve and applied values |
| Per-GALLOP-run / per-iteration progress | Placeholder text updates | **Improve** | Run monitor with phase, iteration, local step, elapsed, ETA, event markers, log |
| Local progress bar + χ² display | Single-device only; no multi-GPU | **Improve** | Streamed throttled progress; clear aggregate mode for multi-GPU |
| Iteration table | Reversed per-iteration table | **Improve** | Convergence chart + iteration table/CSV in Results and live monitor |
| Swarm plot | Altair tick plot per iteration | **Improve** | Interactive distribution by subswarm, best-particle emphasis, tooltips, iteration/run selection |
| Structure viewer | py3Dmol fixed size; H always hidden | **Improve** | Resizable 3D viewer with toolbar: unit cell, H toggle, style, reset view, export image, animation controls |
| Animation of best-particle trajectory | Optional HTML artifact; slow warning | **Keep, improve** | Optional output; playback in Results; downloadable artifact; explicit cost warning |
| Profile plot | DASH-only matplotlib/mpld3 plot + stats | **Keep, improve** | Interactive observed/calc/residual plot with zoom, stats, export; unavailable state for non-DASH |
| Per-run ZIP download link | Base64 data URL per iteration; CWD ZIP | **Improve** | Download center/artifacts: best CIF, per-iteration CIFs, full archive, animation, settings; HTTP streams |
| CIF + settings JSON + animation artifacts | CWD `*_chisqd_*`, settings JSON, HTML | **Keep, improve** | Run-scoped artifact directory + manifest; same content, clean names, provenance |
| View previous results browser | Date-grouped ZIP list, downloads only | **Improve** | Runs history/Archives with metadata, filters, preview, re-download, legacy ZIP reader |
| OOM / unknown error display | Advice to Reset GALLOP + raw text | **Improve** | Structured error panel, recovery actions, duplicate-with-changes, raw detail collapsed |
| Multi-GPU fallback warning | Reporter warning | **Improve** | Persistent banner + provenance in result metadata |
| Streamlit reset/CWD cleanup/AppTest pinning | Implementation details | **Drop** | Removed with Streamlit; replaced by workspace/run lifecycle and browser tests |

### 2.4 Pain points in detail

#### 1. Interaction and state model
- Every widget change triggers a full script rerun; with many inputs the form flickers and focus/scroll can jump.
- The app is one blocking script: clicking Solve freezes the page in a running state, so navigation, cancellation, a second run, or inspecting history is impossible.
- State lives in Streamlit session memory. Refreshing or opening a new tab loses uploads, settings, and live results. The only recovery mechanism is **Reset GALLOP**.
- Settings loaded from an uploaded JSON are merged only when Solve is clicked, so the visible form does not reflect what will actually run; similarly, a discovered learning rate/multiplication factor updates internally without re-rendering the sidebar.

#### 2. Layout and information architecture
- The sidebar stacks Load settings, Save settings, General, Local Optimiser, and Particle Swarm, each with tabs or expanders. A first-time user faces 25+ controls before seeing the file uploader.
- There is no separation between data, structure, configuration, review, execution, and results; everything shares one scrolling column.
- The unit cell, space group, DoF table, reflection count, and resolved hardware are only shown after Solve; contradictions (e.g. invalid device split, H-torsion override) are discovered late.
- Expert settings are simultaneously hidden (backend/PSO flags not rendered) and overwhelming (many basic and advanced controls mixed together).

#### 3. File handling and data safety
- Uploaded files are written to the process CWD under their original names (and deleted there if the checkbox is on). A file with the same name as a local file can be overwritten and then removed.
- Non-UTF-8 uploads raise a decode error; no role validation, no hash, no preview before a solve.
- Output ZIPs, per-iteration CIFs, settings JSON, temp CIFs, and animation HTML all land in CWD and are cleaned with globs (`*_chisqd_*`), which can touch unrelated same-pattern files.
- The results browser depends on CWD and only understands date-named folders and ZIPs; a stray entry can break it (hardened in the lane, but still limited to archives).
- Example data are limited to two DASH datasets with no description of DoF, expected runtime, or why to choose one.

#### 4. Validation and error handling
- Validation happens at click time or deep inside Pydantic/Crystal calls. Restraint errors stop the app with a `ValueError`; 5-field angle restraints are rejected in the lane (historical ambiguity) but the UI still describes a format without a structured editor.
- Invalid PO axis prints a message but does not reliably prevent launch with a stale axis.
- Multi-GPU percentage validation shows an error but does not set the intended multi-GPU device, so the run can proceed on another device while the form displays a contradictory selection.
- The H-torsion guard silently overrides the user's "remove H" choice.
- OOM tells the user to "Reset GALLOP" rather than preserving the setup and offering a safe duplicate with reduced load; unknown errors expose raw exception text without a run log or recovery path.

#### 5. Status, progress and control
- Progress is simulated by repeatedly replacing Streamlit placeholders; local progress updates only every 10 steps and only ~6 characters of χ²; multi-GPU mode has no progress feedback at all.
- No cancellation, pause, restart, queue, or background survival; closing the tab kills any chance of a completion notification.
- No ETA, no phase visibility (learning-rate search vs optimisation), no indication of what special events (global update, torsion-shadow removal, randomise-worst) occurred beyond a text suffix.
- Completion is not marked explicitly; the last iteration simply remains on screen.

#### 6. Results, plotting and downloads
- Plot and table review happens only for the current iteration in the live page; there is no stable result object to revisit after refresh.
- Structure viewer is fixed-size, always hides H, and has no controls; animation is slow and only written as a separate HTML file.
- Swarm, profile, and learning-rate plots are static images or narrow chart embeds; no zoom/export/table fallback; profile is limited to DASH (correctly, but the unsupported state is terse).
- Every iteration rebuilds and embeds a base64 ZIP download link in the page; large archives bloat the DOM and download behaviour is browser/data-URL-dependent.
- Archives are opaque ZIPs: no run summary, no preview of the best structure or metrics, no way to download just the best CIF, no compare.

#### 7. Settings, presets and reproducibility
- Settings save/load exists, but there are no presets, no "what changed from default" view, no explanation of defaults, and no diff preview when importing.
- A settings document is written to CWD at the first iteration and removed after zipping, which is fragile if the process fails before archiving.
- Run provenance is limited to an embedded settings snapshot; there is no upload hash list, resolved backend, device, version, log, or outcome summary in a manifest.
- The typed `optimiser.restraints` contract is already ahead of the UI: the widget UI still uses ad-hoc comma strings in `UIState`, creating two representations and late error handling.

#### 8. Help, onboarding and maintainability
- In-app help is unreachable/dead; users rely on README and blog links. There is no glossary or contextual explanation of PO, DW, ASU, PSO representation flags, profile χ², torsion shadowing, or why a setting matters.
- Tests use Streamlit's `AppTest` and widget monkeypatching; they are valuable pins but UI checks are brittle and there is no browser, accessibility, visual-regression, or live-streaming coverage. The test plan explicitly makes browser-level testing out of scope; the new UI is an opportunity to fix that.

### 2.5 Constraints from the existing codebase

- `import gallop` and the core package must stay UI-free; `ui` is an optional extra; config uses Pydantic; core/optim are Pydantic-free and receive frozen `Settings`.
- `Runner` owns the run loop, reporter protocol, backend selection, caches, multi-GPU, and metadata. The UI must not reimplement the loop or reach into optimiser internals.
- `RunRequest` already carries data file, source, Z-matrices, optional HKL file, name, cutoff, profile/step, save trajectory/CIF flags, MDB file, progress/verbose flags.
- `RunResult` is heavy (arrays, optional trajectories/gradients/profile, metadata); `RunSummary` is the scalar projection intended for UI/logs. The new API must stream summaries/series, not full arrays on every update.
- `Crystal.add_data` supports DASH/GSAS/TOPAS/SHELX; shelex requires HKL plus `.ins`/`.cif`; GSAS `.gpx` is a Python pickle and must remain explicitly warned.
- All external IO (PXRD, Z-matrix, CIF, results, animation) belongs to `gallop.io`/`gallop.report`; the UI should call through these boundaries.
- Existing user settings documents have `run_settings` + `ui_state` shape; typed restraints already exist on `RunSettings.optimiser.restraints`. Migration of saved documents and retirement of `UIState` need an explicit decision (§9.4).
- Multi-GPU uses spawn processes and `MultiGpuBackend`; Windows/Linux packaging and offline assets are real constraints. No shell `pkill` or equivalent cleanup hacks are acceptable.

---

## 3. Proposed operating model and core workflows

### 3.1 Operating model at a glance

**Terminology used in this plan**

- **Workspace** — a named project folder on the server containing uploads, the current draft, run records, presets links, and artifacts. The app creates a default workspace automatically; switching workspaces is available from the header/Start.
- **Run** — one launched computation: one `RunRequest` executed by `Runner.run()` and recorded in history. A Run can contain multiple **GALLOP runs** (following `n_GALLOP_runs`), each of which contains **iterations**, each containing **local-optimisation (LO) steps**. (This resolves the current overloaded word "run": the UI labels `n_GALLOP_runs` as "GALLOP runs per Run".)
- **Draft** — the editable setup that becomes a Run. Persisted server-side; validated continuously; not a scientific result.
- **Preset** — a named, versioned bundle of `RunSettings` plus launch options (profile/step, MDB, animation, etc.), used to fill or compare a draft. Built-in presets are curated; user presets are saved in the library.
- **Artifact** — a file produced or archived for a Run (CIFs, archive ZIP, animation HTML, settings snapshot, manifest, log, plot export).
- **Learning-rate phase** — optional pre-run search that chooses `lr` (and optionally `mult`) and records the sweep in the run metadata.
- **Run lifecycle states** — `Draft → Queued → Preparing → Learning rate (optional) → Running → Finalising → Completed | Failed | Cancelled | Interrupted`.

**Principles**

1. **The server owns truth and lifecycle.** Browser refresh never loses setup or a run; the UI is a view onto workspace and run state.
2. **Inputs are snapshotted.** Launching a Run copies/hashes the selected input files and settings into the Run record; later edits or deletions cannot change what ran.
3. **Nothing writes to the process CWD.** All files live under the workspace root; downloads are normal HTTP streams.
4. **Validation is staged and visible.** A readiness panel continuously reports parsed structure facts, blocking issues, warnings, and the resolved execution plan.
5. **Advanced settings are discoverable, not hidden.** Standard surfaces cover common work; "Advanced" and "Expert" groups expose every field with descriptions and reset-to-default.
6. **Never silently override user intent.** Conflicts (e.g. H-torsion) require an explicit choice; fallbacks are announced persistently and recorded.

### 3.2 Workspace and project model

```
Workspace:  Famotidine-form-B
├── uploads/                  # immutable uploaded inputs: original name, sha256, size, kind
├── draft.json                # current editable setup + version counter
├── presets/                  # optional workspace-specific presets
└── runs/
    ├── <run-id>/             # immutable record, created at launch
    │   ├── inputs/           # snapshot of exact files used
    │   ├── request.json      # RunRequest-equivalent snapshot (typed, versioned)
    │   ├── settings.json     # requested RunSettings snapshot (effective values live in settings_summary/metadata.tuning)
    │   ├── manifest.json     # provenance: hashes, versions, device, resolved backend, warnings
    │   ├── log.txt           # structured/text run log
    │   └── outputs/
    │       ├── cifs/         # per-iteration CIFs and best CIF
    │       ├── <name>_run_<n>.zip
    │       ├── animation_iter_<n>.html
    │       └── series/       # downsampled plot data / report JSON
    └── ...
```

- **Default location:** platform user-data area (same conventions as current user settings), e.g. `gallop/workspaces/default`; user can configure a root in Settings. The UI always displays the workspace path; local-mode users can open it in a file manager.
- **Workspace switcher:** header dropdown; Start shows recent workspaces and runs. Creating/renaming/deleting a workspace is explicit; deleting requires typing/confirming and explains that runs and artifacts are removed.
- **Uploads:** dropped/selected files are stored with unique IDs and sanitized storage names under `uploads/`; original filename, size, SHA-256, upload timestamp, detected role, and encoding checks are recorded. A same-named upload never overwrites an existing file.
- **Role model:** a workspace draft can contain at most one active file per role (primary data, cell/space group, HKL, MDB, settings document) plus a list of Z-matrix files and optional profile data. Uploading/replacing a role warns if it changes discovered structure facts.
- **Old `GALLOP_results` compatibility:** Library › Archives includes a read-only "Legacy archives" section that lists `GALLOP_results/<date>/*.zip` when a folder is added by the user; this preserves the old "View previous results" download capability during transition without writing to CWD. Permanent support is not required after migration.

### 3.3 The core workflow, step by step

#### Step 0 — Launch and orient (Start)
1. `gallop-ui` starts the local server and opens the browser to the Start screen (or prints the URL in remote/no-browser mode).
2. Start shows: **New run**, **Try an example**, recent runs/workspaces, and a **System readiness** card (detected GPUs and memory, CUDA/Triton availability, default backend resolution preview, workspace path, version).
3. A first-time user sees a short onboarding checklist and links to data-preparation guides.

#### Step 1 — Data setup (Setup › Data)
1. Choose **Upload files** or an **example** (cards show programme, fragments, DoF, brief description).
2. Choose the data programme card: DASH, GSAS-II, TOPAS (experimental), or SHELX (experimental). The card lists required and optional file roles in plain language.
3. Drop or select files. The UI classifies files by extension/role, shows each file with size and detected role, and lets you correct a role if needed.
4. For DASH, optionally enable **Optimise using profile χ²** and set **Profile step size**. For other programmes, the profile option is shown as unavailable with a reason.
5. Optionally add an MDB `.dbf` torsion-distribution file with an explanation of how it seeds internal coordinates.
6. For GSAS-II, an inline trust notice explains that `.gpx` is a Python pickle that can execute code; the file is accepted but the warning remains visible until acknowledged or until the run.
7. Inline validation runs: missing required roles, unsupported formats, unreadable/encoding errors, truncated files, malformed Z-matrices. Blocking issues appear in the readiness rail; warnings do not block.
8. Optional: **Import settings** from a saved document or preset; a grouped diff preview lets you apply all or selected groups, and the applied values are immediately visible in the form.

#### Step 2 — Structure and validation (Setup › Structure)
1. Confirm **structure identity**: name (auto-derived from the primary file, editable, with a clean slug preview), data-collection temperature, and **Remove H atoms for speed** with a plain-language explanation.
2. The structure summary is computed and displayed live:
   - Space group and setting resolved from the data/CIF/INS, with a note if non-standard.
   - Unit cell (a, b, c, α, β, γ, volume).
   - Data programme, wavelength, reflections available and selected (after reflection percentage/cutoff), data resolution.
   - Fragment table: Z-matrix filename, atom count, DoF, H-torsion warning badge, and total DoF.
   - Warnings: e.g. H-torsion definitions with H removal requested.
3. If the H-torsion conflict exists, the UI blocks the step until the user makes an explicit choice:
   - **Include hydrogens for this run** (recommended if you cannot regenerate the ZM; sets `ignore_H_atoms=false` and records the override), or
   - **Cancel** and return to regenerate the Z-matrix (links to the README guidance).
4. **Restraints** live in a dedicated card (or sub-step) of Structure: a structured table for distance, angle, and torsion restraints with atom-label pickers/autocomplete from loaded fragment atoms, target value with units, positive weight, enable/remove/duplicate, and inline validation. Empty list means no restraints. Restraint weight type is selectable with explanations. (Details in §5.8.)
5. If the user has `Use examples`, names/files/cell/fragments are filled automatically and this step is mostly review.

#### Step 3 — Run settings (Setup › Settings)
1. **Preset bar:** choose a built-in or user preset (or "Library default"), with a one-line summary and "changed from default" count. Selecting a preset fills the form and shows a diff preview; the draft is not overwritten until confirmed or applied (or presets apply directly with an undo toast — see §5.2).
2. **Cards with progressive disclosure:**
   - **Run plan** — GALLOP runs per Run, iterations per GALLOP run, seed, save-trajectory animation; total iterations/particles summary; rough time expectation only after calibration (or "unknown until first iteration").
   - **Hardware** — device selector with auto/CPU/GPU cards (name, memory, availability), multi-GPU split rows with percentage inputs and live total (100%), memory-friendly warm-up option, and a **Resolved backend preview** (requested vs resolved, with reasons).
   - **Local optimiser** — algorithm, LO steps, learning-rate mode (auto-search vs manual), schedule and cooldown, loss, reflection percentage, correlation cutoff, DW factors, torsion shadowing. All standard controls visible; schedule-dependent fields appear conditionally.
   - **Particle swarm** — swarms, particles per swarm, live total particles, global update and frequency, randomise worst and settings, advanced inertia/velocity controls.
   - **Calculation/data** — PO correction and Miller index, reflection percentage, cutoff, DW factors (grouped with optimiser/data where semantically clearest).
   - **Expert: PSO representation & symmetry** — `pso_representation`, quaternion correction, Haar initialisation, ASU handling, PERM, clamp fraction, each with default, description, and a "technical" note; hidden unless Expert mode is toggled on.
   - **Expert: Backend & compilation** — explicit `backend`, geometry/intensity overrides, block size, compile allow/mode; auto is default and recommended; explicit requests are validated against host capabilities before launch.
3. Every changed field shows a subtle "changed" dot/chip; each section has "Reset section to defaults"; a "Show only changed" filter is available. Descriptions/defaults come from the settings schema so they cannot drift.
4. The readiness rail updates live with blocking issues, warnings, and a concise **what will run** summary (e.g. "2 GALLOP runs × 100 iterations × 10,000 particles; CPU; resolved reference+reference; 1,234/3,000 reflections; 1 restraint").

#### Step 4 — Review and launch (Setup › Review & Launch)
1. Review shows a concise summary:
   - Inputs and provenance (files, programmes, Z-matrices, sizes/hashes).
   - Structure snapshot (cell, space group/setting, DoF, reflections, resolution).
   - Effective settings, with changed-from-default and preset name.
   - Hardware/backend resolution and fallback notes.
   - Planned outputs (CIF per iteration, best CIF, archive, animation if enabled, profile if enabled) and estimate of artifacts.
   - Blocking issues (none) and warnings requiring acknowledgement.
2. Actions: **Launch run**, **Add to queue**, **Save as preset**, **Export settings**, **Back**.
3. Launch creates the Run record, snapshots inputs and settings, starts the compute process, and navigates to Runs › live monitor. If queued, the run appears in the queue with position and can be reordered/cancelled.
4. After launch, the draft remains available; editing it creates a new draft for the next run, and **Duplicate run** from Results pre-fills a draft from a completed snapshot.

#### Step 5 — Live monitor and control (Runs)
1. The monitor shows the active Run (and queue/history below):
   - Phase indicator: Preparing → Learning rate → Running → Finalising.
   - GALLOP run progress (e.g. "GALLOP run 2 of 3") and iteration progress ("Iteration 47 of 100").
   - Local-optimiser progress within the iteration (if available) with current minimum χ².
   - Elapsed time and ETA after enough samples.
   - Best χ² so far with sparkline/convergence chart, and event markers for global update, torsion-shadowing removal, and randomise-worst.
   - Collapsible live log and per-run metadata.
   - Controls: **Cancel**, **Duplicate with settings** (available after completion or failure), **View results** (available as soon as first iteration completes, and final at completion).
2. Multi-GPU mode shows aggregate iteration progress and an explicit note that per-device local progress is not streamed; no fake progress bar.
3. Navigation and page refresh do not stop the run. The client stores only view preferences locally; run state is fetched from the server and reattached via SSE.

#### Step 6 — Results and analysis (Results)
1. When a run completes (or while partial results exist), open Results:
   - Summary metrics: best χ², best χ² with H (when available), profile χ² and ratio to Pawley χ² (DASH/profile), best iteration, elapsed time, seed, resolved backend, warnings.
   - **Structure** tab: interactive 3D viewer with unit cell, assembly, atom style, H show/hide toggle, reset view, export image/CIF; animation controls if trajectory was saved; iteration selector to view the best structure from a chosen iteration when snapshot exists.
   - **Convergence** tab: best χ² vs iteration, local progress marks (if retained), learning-rate sweep as a separate card/inset, event markers; zoom/export/table.
   - **Swarms** tab: particle χ² distribution grouped by subswarm for current or selected iteration, highlighting the best particle and global best; zoom/tooltips/table.
   - **Profile** tab (DASH): observed vs calculated profile and residual (ΔI/σ) with zoom; compare to Pawley reference; non-DASH shows a clear unavailable state.
   - **Iterations** tab: table of iteration, best χ², best-with-H, profile χ², elapsed, CIF link; downloadable CSV.
   - **Files** tab: best CIF, all iteration CIFs, archive ZIP, animation HTML, settings snapshot, manifest, log; individual downloads and "Download all (ZIP)".
   - **Provenance** drawer: input files/hashes, request/settings snapshots, resolved backend, device, package versions, warnings, raw error if failed.
2. Completion is obvious (status pill, summary header, notification), not just "last iteration still on screen".

#### Step 7 — Compare, archive and clean up
- Select 2–4 runs from Runs history → **Compare**: settings diff table, metrics table, overlaid convergence curves, side-by-side structure viewers, profile overlay only when datasets match; clear warning when comparing different structures/data.
- Archive: searchable history with status, structure, date, best χ², backend; open, duplicate, download, delete (with confirmation), export manifest.
- Clean up: delete a workspace/run with confirmation; optional retention policy in Settings (never automatic before explicit configuration).

### 3.4 End-to-end user journeys

#### Journey A — First run in five minutes (novice, single GPU or CPU)
1. Opens `gallop-ui`; Start shows "Try Famotidine form B" and a readiness card showing GPU or CPU.
2. Clicks the example card; Setup opens on Data with DASH, `.sdi`, `.zmatrix` already filled; structure summary shows cell, space group, 10,000 default particles, 100 iterations, no restraints.
3. Clicks through Structure (accepts derived name, no H-torsion issue) and Settings (keeps **Library default**); sees resolved device/backend ("CUDA — reference+fused" or "CPU — reference").
4. Review & Launch shows no blockers; clicks **Launch run**. Runs monitor shows learning-rate phase then iteration progress with best χ² falling.
5. On completion, opens Results; sees best structure, convergence curve, downloads best CIF and archive.
   *Success evidence:* no manuals read, no settings edited, no errors, outputs valid, time to first download measured.

#### Journey B — New DASH dataset with fragments and restraints (Pratibha, intermediate)
1. Start → New run. Uploads `.sdi`, `.pik`, two `.zmatrix` files; programme DASH auto-selected; profile χ² enabled; step 2.
2. Structure step shows unit cell, space group setting, reflections used, DoF per fragment; one ZM warns about H-defined torsion while "remove H" is on → chooses "Include H for this run" (override recorded).
3. Adds two distance restraints and one torsion restraint in the table editor; atom autocomplete suggests labels from loaded fragments; a typo is flagged inline before leaving the row.
4. Selects "Quick check" preset (candidate preset, clearly showing changes from default: fewer GALLOP iterations/particles; label warns non-production), reviews and launches; watches progress; cancels the trial when trend is poor; inputs remain intact.
5. Clicks **Duplicate run**; changes to "Library default" production plan with 2 GALLOP runs; queues/launches; later downloads archive and compares runs.

#### Journey C — Multi-GPU power user (Alex)
1. Opens workspace with prepared files; Hardware card lists two GPUs with memory; chooses **Multiple GPUs**, assigns 60% / 40%; live total shows 100%; validation confirms both devices available.
2. Review shows resolved multi-GPU execution and warns that per-device local progress is not streamed; launches.
3. Monitor shows aggregate iteration progress, best χ², elapsed, ETA estimate; run completes; manifest records device split, resolved backend, versions, seed, input hashes.
4. Opens Expert › Backend on a small trial, tries an explicit compile/fused setting; review validates capability before launch and either accepts or explains exactly why unavailable; auto fallback is visible if it happens.
5. Compares two runs with different PSO/back-end settings; settings diff highlights changed fields; convergence curves overlay.

#### Journey D — Remote server over SSH tunnel (Rina)
1. On server: `gallop-ui --host 127.0.0.1 --port 8000 --no-browser`; on laptop: SSH local forward `-L 8000:127.0.0.1:8000`.
2. Opens `http://localhost:8000`; System readiness shows remote GPU and workspace path.
3. Uploads files through browser; run proceeds server-side; closes laptop lid, reopens, refreshes; Results still attached to server workspace; downloads via browser.
4. For non-loopback binding, launcher prints a warning and requires a token/one-time access URL unless explicitly disabled; docs show secure remote usage.

#### Journey E — Recovery after OOM or backend fallback
1. During a large run, CUDA OOM occurs. Compute process exits cleanly; run status becomes **Failed**; completed iterations remain in Results and the run log records the error.
2. Error panel explains: "GPU ran out of memory during local optimisation", shows completed iterations and suggests concrete actions: reduce total particles, reduce reflection percentage, enable memory-friendly warm-up, or switch to CPU/single GPU; raw error is available in a details disclosure.
3. User clicks **Duplicate with reduced load**; a new draft opens with suggested changes highlighted (not yet saved) and support to launch; original run and inputs remain untouched. No "Reset GALLOP".
4. If compile tier failed mid-run and auto-fell back, the run continues and a persistent warning banner plus manifest entry show the fallback; Results for other runs indicate resolved backend.

#### Journey F — Saved preset and reproducibility
1. User tunes settings, opens **Save as preset**, names it "Famotidine 2×GPU"; preset saves `RunSettings` + launch options with schema version and description.
2. Later on another workspace, selects that preset; diff preview shows values and changed-from-default count.
3. Every run stores its effective settings snapshot, request, inputs hashes, resolved backend, device, versions, and seed; exporting settings from a run reproduces it (noting CUDA nondeterminism caveat when seeded).

### 3.5 Presets versus advanced settings

**Principle:** defaults come from the library `RunSettings` and `Default.json` (single source of truth); presets are transparent configuration bundles, never silent magic.

- **Built-in presets (curated with a domain owner, not invented ad hoc by design/engineering):** initial candidates should include at least **Library default** (exact current defaults), a clearly labelled **Quick trial** (short non-production run to verify inputs/trend), a **Production** preset (more GALLOP runs/iterations, values approved by maintainer), a **Memory-constrained GPU** preset (fewer particles/reflections + warm-up), and **CPU** or **Single GPU** variants. Every preset opens with a diff preview and displays values changed from the library defaults. Presets must never alter scientific defaults silently; values and names are approved and versioned.
- **User presets:** save current `RunSettings` + launch options (profile/step, MDB, animation, structure settings) under a name; duplicate, edit, delete, export/import JSON.
- **Advanced vs Expert:**
  - **Standard:** fields a competent user needs for a normal solve (data, structure, runs/iterations, GPU selection, swarms/particles, optimiser, LR search, reflection %, restraints, common PSO controls).
  - **Advanced:** less frequent but legitimate controls (loss, schedule/cooldown, global update, randomise worst, inertia/velocity, torsion shadowing, PO, DW, cutoff, warm-up).
  - **Expert:** PSO representation/symmetry flags and backend/compile controls; enabled by a persisted "Show expert settings" toggle in Settings/header; explanations and warnings included. This preserves parity with JSON-only capabilities while protecting novices.
- **Settings discovery:** each field has a schema-derived label, plain-language help, default badge, unit, and "why it matters"; a settings search/filter is available in Advanced/Expert panels; "changed from default" chips and a diff view at Review.
- **No hidden settings:** anything that affects a run and is reachable through JSON/env must be reachable through the UI (or explicitly listed as a launch/diagnostic-only safeguard). Env overrides are reported in Diagnostics and Run provenance as "from environment", with the effective value.

### 3.6 Learning-rate search workflow

- If `find_lr` is on, the run lifecycle includes a **Learning rate** phase before optimisation; the monitor shows a distinct progress bar and the sweep status ("running sweep, trial k of n" if available), without pretending to show iteration progress.
- On completion, show a compact result card: selected learning rate, multiplication factor (when auto), and an interactive sweep curve (raw loss vs lr; normalised comparison plot; line/chart toggle; "apply/override" only if the user wants—by default the searched value is used for the run, matching current behaviour).
- If `find_lr` is off, display the manual learning rate and schedule; Review shows that no search will run.
- The effective searched values are recorded in the run's settings snapshot and provenance, and visible in Results. Learning-rate failure is a distinct error state with source and recovery (try manual lr or fewer particles), not an "unknown error".
- Learning-rate search uses the same request/device semantics as the run; multi-GPU uses the first split as today, and the UI states that clearly.

### 3.7 Multi-GPU and local execution

- **System readiness** enumerates CUDA devices with index, name, total memory (and free memory if cheaply available), compute capability where available, Triton availability, and compile availability. If no GPU, it shows CPU mode with a clear "will run on CPU; expect slower solves" note.
- **Device choice:** Auto (default), CPU, individual GPU, or Multiple GPUs. Auto resolves at launch and the preview shows what it will resolve to on the current host, with reasons.
- **Multi-GPU split:** rows for selected GPUs with percentage inputs, live sum indicator, quick equal-split button, and validation: at least two GPUs selected, percentages non-negative and summing to 100, selected GPUs exist on the host. Error messages are field-level and block Launch (rather than letting a mismatch proceed on the wrong device).
- **Fallback:** if a saved loading/multi setting is opened on a host with fewer GPUs, the draft shows a blocking warning and offers explicit choices: select available devices, fall back to single/CPU, or keep config for another host (Launch disabled until resolved). At runtime, Runner's own fallback warnings are surfaced as banners and recorded in provenance.
- **Honest progress:** multi-GPU streaming shows aggregate iteration/local progress and labels per-device progress as unavailable; if per-device progress is later added to `MultiGpuBackend`, the UI can show it without changing the screen model.
- **Concurrency:** by default one active compute run at a time per server/workspace to avoid GPU contention and OOM; additional runs go to a queue. A later setting may allow concurrent CPU runs or explicit GPU assignment per queue item; not required for MVP.

### 3.8 Run comparison and history

- **History** is a first-class list (not just files): id, display name, structure, status, best χ², elapsed, created time, programme, resolved backend, device, seed, tags/workspace; filters and sort; actions open results, duplicate, export, download, delete.
- **Comparison:** select 2–4 runs; show:
  - Metrics table (best χ², with-H χ², profile χ²/ratio, elapsed, iterations completed, GALLOP runs completed, resolved backend, seed, device).
  - Settings diff table (only fields that differ; grouped by section; default values noted).
  - Convergence overlay (best χ² vs iteration; same axis; clear legend with run colour + label; log-scale toggle if helpful).
  - Structure side-by-side (linked rotation optional) and profile overlay only if data source/programme match (otherwise disable with reason).
  - Provenance differences (input hashes, versions).
- Comparing different structures/datasets is allowed for settings/performance review but displays a prominent "different inputs" notice and suppresses misleading profile overlays.

### 3.9 Results analysis, plots, structure viewing and animation

- **Structure viewer**
  - Uses vendored 3Dmol.js (or a comparable offline viewer) in an interactive canvas sized to its panel (minimum 420×360, resizable/fullscreen).
  - Default view: full-cell assembly with unit cell and moderate sphere/stick style (matching current py3Dmol behaviour).
  - Toolbar: reset view, toggle unit cell, toggle hydrogens (default hidden for clarity, user can show; state persisted per user), element colour legend/style switch, snapshot PNG, download CIF; optional atom labels/selection for restraint authoring later.
  - If trajectory/animation is saved: playback controls (play/pause, frame slider, speed), with note that animations slow optimisation and increase artifact size. Animation is also downloadable as standalone HTML/artifact for parity with current behaviour.
  - If a run is incomplete or failed before any CIF, show an explicit empty state and reason.
- **Swarm plot:** distribution of particle χ² by subswarm (strip/violin/jitter), highlighting best particle per swarm and overall best, with run/iteration selector; tooltips show particle index/χ²; table alternative and CSV export. Keep it responsive for 10k–100k particles via downsampling/canvas; full data available via artifact/CSV.
- **Profile plot (DASH):** observed vs calculated overlays and residual panel (ΔI/σ), synced zoom/pan, hover readouts, legend toggle; stats (χ²_int, χ²_prof, ratio to Pawley) as metric tiles with definitions; table/CSV export; if `ignore_H_atoms` was used, show "stats with H included" as current app does. Clear unsupported state for non-DASH.
- **Convergence plot:** best χ² per iteration with markers for special events and selected/best iteration; optional log scale; elapsed-time x-axis toggle; downloadable series.
- **Learning-rate sweep:** raw and normalised curves matching current diagnostic intent (y=x, 0.5x, 0.25x guides, approximate gradient), with chosen point marked.
- **Iteration table:** iteration, best χ², with-H, profile χ², elapsed, artifact link; virtualised for long runs; sort/export.
- **Exports:** best CIF, selected/per-iteration CIFs, archive ZIP, animation HTML, settings snapshot, manifest, CSV series, PNG/SVG plot export. Filenames are readable and collision-free (§5.9).

### 3.10 Export, download, CIF and reproducibility

- **Downloads:** normal HTTP artifact endpoints with `Content-Disposition`; archive generation server-side; progress for large archives; no base64 in DOM.
- **Contents of a run archive (parity plus provenance):**
  - `cifs/` per-iteration best CIFs (matching current `*_chisqd_*` outputs) and a clearly named `best_<name>.cif`.
  - `settings.json` — requested `RunSettings` snapshot; effective resolved values (including tuning and post-learning-rate selection/mult values) live in `settings_summary` and `metadata.tuning`/`manifest.metadata`.
  - `request.json` — snapshot of the request (inputs, source, profile/step, save flags).
  - `manifest.json` — input file names/hashes, package versions, device, resolved backend/fallback notes, seed, timestamps, run outcome, warnings.
  - `animation_*.html` if enabled.
  - `log.txt` and optionally `series/` CSV or JSON.
- **Reproducibility:** every run records exact effective settings, input hashes, seed, resolved backend, device, versions, and warnings. Export settings/preset can recreate a run; a "Duplicate this run" action prefills a new draft from the snapshot. UI copy notes that seeded CUDA runs may still be non-deterministic, as current app does.

### 3.11 Saving and loading presets, settings and provenance

- Settings document remains the canonical `RunSettings` (+ launch options) representation, versioned with `schema_version` for the new app; user settings are stored in the library and exportable/importable as JSON.
- Legacy `RunSettings` + `UIState` documents can be imported with an explicit preview that explains any migration (restraint strings → typed restraints; name/animation/memory options → request/draft fields). Whether to support legacy import permanently or only as a one-time tool is a maintainer decision (§9.4).
- Presets: built-in read-only (from package data) and user-writable; saved with name, description, schema version, created/modified time; editing shows diff; delete confirms; export/import supported.
- Provenance surfaces in Setup (inputs), Review (planned execution), and Results (manifest/log). Nothing relies on files written to CWD or embedded base64.

### 3.12 Error and recovery model

| Error class | Examples | UI treatment |
|---|---|---|
| **Validation / blocking** | Missing data/ZM, SHELX missing HKL/CIF/INS, invalid restraint, bad PO axis, bad device split, invalid cooldown/LR, incapable explicit backend | Inline field error + readiness blocker; Launch disabled; focus/scroll to first error from summary |
| **Data/parse** | Malformed Z-matrix, corrupt CIF/SDI, unsupported encoding, wrong file role, untrusted GSAS warning | File-level error with source filename and line/reason; allow remove/replace; never crash the form |
| **Warning / intent override** | H-torsion conflict, loaded multi config not matching host, animation cost, large particle plan, legacy setting migrated | Warning card with explicit choice or acknowledge; recorded in provenance if accepted |
| **Runtime failure** | OOM, unknown optimisation exception, learning-rate search failure, worker crash | Run status Failed; preserved inputs and completed iterations; error panel with cause, recovery actions, log/raw details collapsed; no global reset |
| **Backend fallback** | Auto fallback from fused/compile; insufficient GPUs fallback | Persistent banner during run; manifest and Results metadata record requested vs resolved backend; explanation of impact |
| **Cancellation** | User cancels active run/queue item | Status Cancelled; completed iterations preserved and viewable/downloadable; log contains cancellation point |
| **Interrupted** | Server restarted/lost while run active | On recovery, run marked Interrupted; snapshot available to duplicate/rerun; explains compute cannot be resumed in-process |

### 3.13 Help and onboarding

- **Start onboarding:** 3-step checklist (`Prepare files → Run an example → Understand results`) shown only until completed/dismissed; links to data-preparation guides.
- **Help & Docs screen:**
  - Quickstart: local, remote/SSH, notebook/cloud tunnel installation and launch.
  - Data preparation per programme (DASH, GSAS-II, TOPAS, SHELX), required files, common mistakes, GSAS pickle security note.
  - Z-matrices: format, hydrogen ordering rule, H-torsion warning and how to regenerate.
  - Restraints guide with distance/angle/torsion formats and examples.
  - Settings reference generated from the typed schema (labels, defaults, descriptions, units) with search.
  - Understanding results: χ² (intensity vs profile, ratio to Pawley), DoF, swarms/particles, learning rate, torsional shadowing, backend options, ASU/PERM/representation flags.
  - Troubleshooting: OOM, backend fallback, cancellation, failed LR search, workspace locations, reading logs.
  - Diagnostics: versions, devices, backend resolution, workspace root, environment overrides, download log bundle.
- **Contextual help:** every advanced/expert field has an info popover; empty/error states link to the relevant guide; keyboard shortcut overlay (`?`).

---

## 4. Information architecture and screen design

### 4.1 Site map and navigation

```
GALLOP
├── Start                    (orient, examples, recent runs, system readiness)
├── Setup                    (4-step draft builder)
│   ├── 1 Data
│   ├── 2 Structure & restraints
│   ├── 3 Run settings
│   └── 4 Review & launch
├── Runs                     (live monitor + queue + history)
│   ├── Active / Queue tab
│   └── History tab
├── Results / Compare        (selected run analysis; compare drawer/mode)
├── Library
│   ├── Presets
│   ├── Settings documents
│   ├── Examples
│   └── Archives (incl. legacy GALLOP_results reader)
└── Help & Docs
    ├── Quickstart
    ├── Data preparation
    ├── Restraints & Z-matrices
    ├── Settings reference
    ├── Troubleshooting
    └── Diagnostics / About
```

**Global navigation:** left rail with icon + label for Start, Setup, Runs, Results, Library, Help; collapsible to an icon rail with tooltips. Header contains: workspace switcher (or workspace name), current draft/run breadcrumb, reset/new run action, run status pill if a run is active (clicking jumps to monitor), theme toggle, settings (app preferences), and help. No navigation is ever disabled while a run executes.

**Routes (for deep links and refresh restore):**
- `/` — Start
- `/setup/:workspaceId/:step` (`data`, `structure`, `settings`, `review`)
- `/runs` and `/runs/:runId`
- `/results/:runId`, `/results/compare?ids=...`
- `/library/:section`
- `/help/:topic`

### 4.2 Global shell wireframe

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  GALLOP        [Workspace: Famotidine ▾]   Draft: Famotidine / Setup 3 of 4  │
│  icon                          [● Run active: 47%]  [☼]  [Settings]  [Help ?]│
├───────────────┬──────────────────────────────────────────────────────────────┤
│  Start        │                                                              │
│  Setup        │   MAIN CONTENT (12-col grid, max 1440 px)                    │
│  Runs         │                                                              │
│  Results      │                                                              │
│  Library      │                                                              │
│  Help         │                                                              │
│               │                                                              │
│  [CUDA: 1×RTX]│                                                              │
│  v0.2.x       │                                                              │
└───────────────┴──────────────────────────────────────────────────────────────┘
```

- Left rail 224 px expanded / 64 px collapsed; header 56 px; content padding 24–32 px; 12-column grid with 24 px gutters; comfortable density default, compact density option in app preferences.
- Mobile/small screens are not a primary target; below 1024 px the rail collapses and two-column layouts stack.

### 4.3 Screen designs

#### 1. Start

**Purpose:** orient, launch quickly, show system readiness and recent work.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Start                                                                        │
│  ┌──────────────────────────────────────────────────────────────────────────┐  │
│  │  Solve a crystal structure with GALLOP                                   │  │
│  │  Local, GPU-accelerated structure determination from powder diffraction. │  │
│  │  [ New run ]  [ Try an example ]                                         │  │
│  └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                                │
│  ┌─ System readiness ───────────────────┐  ┌─ Examples ───────────────────────┐ │
│  │ ● CUDA available: 1 × RTX 2060 (6GB) │  │ Famotidine form B   DASH · 1 ZM   │ │
│  │   Auto backend → reference + fused   │  │ Verapamil HCl       DASH · 2 ZMs  │ │
│  │   Torch 2.7.1 · Triton 3.3.x         │  │ [Open example]                    │ │
│  │   Workspace: ~/.local/share/...      │  │ (DoF and run estimate per card)   │ │
│  │   [Details & diagnostics]            │  └───────────────────────────────────┘ │
│  └──────────────────────────────────────┘                                        │
│                                                                                │
│  Recent runs                                                        [View all] │
│  ┌────────────────────────────────────────────────────────────────────────────┐  │
│  │ Name              Status      Best χ²   Elapsed   Backend   Actions        │  │
│  │ Famotidine run 3  Completed   1234.5    4m12s     ref+fused [Open] [⋯]     │  │
│  │ Verapamil run 1   Failed/OOM  —        1m03s     ref       [Open] [Retry]  │  │
│  └────────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

- Empty state: onboarding checklist + "New run" + example cards; no fake metrics.
- Loading state: skeleton cards for readiness/recent runs.
- System readiness loading/error: "Checking devices…" / "Could not query GPU; CPU mode available; details".

#### 2. Setup — shared layout

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Setup · Famotidine                            [Save preset]  [Import ⋯]    │
│  ①Data ───── ②Structure ───── ③Settings ───── ④Review & launch               │
├───────────────────────────────────────────────┬──────────────────────────────┤
│  MAIN FORM (8 cols)                           │  READINESS (4 cols, sticky)  │
│  ...stage content...                          │  ✓ Data parsed               │
│                                               │    DASH · P1 21/c 1          │
│                                               │  ✓ Fragments: 1 ZM, 12 DoF   │
│                                               │  ⚠ H-torsion definitions...  │
│                                               │  ✕ Restraint row 2: invalid  │
│                                               │  ─────────────────────────   │
│                                               │  Planned run:                │
│                                               │  1 GALLOP run · 100 iters    │
│                                               │  10,000 particles · CUDA     │
│                                               │  Backend: auto → ref+fused   │
│                                               │  [Continue →] (blocked/OK)   │
└───────────────────────────────────────────────┴──────────────────────────────┘
```

**Stage 1 — Data**

- Source selector (segmented/cards): Upload files / Use example.
- Programme cards (DASH, GSAS-II, TOPAS, SHELX) with a compact checklist of required and optional files; changing programme explains which currently uploaded files do not apply and offers keep/clear.
- Dropzone: "Drop data and fragment files here, or Browse"; accepted extensions shown dynamically by programme. Files appear in a role table: filename, role (editable), size, detail (e.g. ZM atoms/DoF), status (parsed/warning/error), remove. Mismatches are flagged; users can assign roles manually.
- DASH profile row: checkbox + step input; excluded with explanation for other programmes.
- MDB row: optional upload with explanation "torsion distributions for internal-coordinate seeding (optional)".
- GSAS trust notice: persistent amber inline notice with explicit statement; if a `.gpx` is loaded, file row shows a shield/warning icon; review repeats the acknowledgement.
- Settings import link: opens a drawer with file picker/drop, parsed groups, diff preview, "Apply selected".
- Readiness: "Data parsed" only when required roles are valid; shows programme, space group, cell summary; errors list with links to the file/field.

**Stage 2 — Structure & restraints**

```
┌─ Identity ──────────────────────────────┐  ┌─ Unit cell & space group ────────┐
│ Structure name: [Famotidine        ]     │  │ Space group: P 1 21/c 1 (SG 14)  │
│ Slug: famotidine                         │  │ a  b  c  α  β  γ  V              │
│ Temperature: [0.0] K                     │  │ 12.1 ...                          │
│ ☑ Remove H atoms for speed (?)           │  └──────────────────────────────────┘
└─────────────────────────────────────────┘  ┌─ Reflections & data ─────────────┐
┌─ Fragments ─────────────────────────────┐  │ Reflections: 1,234 / 3,000       │
│ FOGVIG03_1.zmatrix  19 atoms  12 DoF    │  │ Resolution: 0.82 Å · λ 1.5406 Å  │
│ [+ Add Z-matrix]                        │  └──────────────────────────────────┘
└─────────────────────────────────────────┘
┌─ Restraints ────────────────────────────────────────────────────────────────┐
│ [Distance] [Angle] [Torsion]    Weight type: [chisqd ▾]   [+ Add restraint] │
│ ☑ C1 – C2     1.54 Å    weight 0.5   ✓                                      │
│ ☑ C1 – C2 – C3 – C4   −65.0°  weight 0.5  ✕ atoms C9 missing   [Delete]     │
│ Hint: type an atom label; suggestions come from loaded fragments.            │
└──────────────────────────────────────────────────────────────────────────────┘
```

- Blocking conflict card for H-torsion with radio choice and guidance link.
- Structure viewer preview here is optional (full viewer in Results); a compact fragment/unit-cell visualization could be a later enhancement, not required for parity.

**Stage 3 — Run settings**

```
┌─ Presets ────────────────────────────────────────────────────────────────────┐
│ [Library default ✓] [Quick trial] [Production] [My presets ▾]  [Save as…]   │
│ Also set: GALLOP runs, iterations, particles, hardware, optimiser, PSO…      │
│ Changed from default: 3 fields (view diff)                    [Reset all]   │
└──────────────────────────────────────────────────────────────────────────────┘
┌─ Run plan ───────────────────────────────┐  ┌─ Hardware & backend ───────────┐
│ GALLOP runs per Run: [ 1 ]              │  │ Device: [Auto ✓] [CPU] [GPU0]  │
│ Iterations per run:  [ 100 ]             │  │ [Multiple GPUs…]               │
│ Seed: [-1] (? randomise)                 │  │ Multi split: GPU0 [60]%         │
│ ☐ Save trajectory animation (slow)       │  │             GPU1 [40]% = 100%   │
│ Total: 1 run × 100 iters × 10k particles │  │ ☐ Memory-friendly warm-up (?)  │
└──────────────────────────────────────────┘  │ Resolved: CUDA 0 · ref+fused    │
                                               │ [Expert backend settings ▸]     │
                                               └──────────────────────────────────┘
┌─ Local optimiser ────────────────────────────────────────────────────────────┐
│ Algorithm [Adam ▾]   LO steps/iter [500]                                    │
│ Learning rate: (●) Find automatically   ( ) Manual [0.0500]                 │
│   ☑ Auto multiplication factor   Schedule [1cycle ▾]  Cooldown [100]        │
│ Loss [sum ▾]   Reflections [100]%   Cutoff [20]%   ☑ DW factors             │
│ [Advanced optimiser: torsion shadowing, PO… ▸]                               │
└──────────────────────────────────────────────────────────────────────────────┘
┌─ Particle swarm ─────────────────────────────────────────────────────────────┐
│ Swarms [10]  Particles/swarm [1000]  Total 10,000                            │
│ ☐ Periodic all-swarm global update  Freq [100]                              │
│ ☐ Randomise worst  [10]% every [101] iters                                   │
│ [Advanced PSO: c1/c2, inertia, velocity limits ▸]   [Expert PSO flags ▸]    │
└──────────────────────────────────────────────────────────────────────────────┘
```

- Collapsible sections remember open/closed state; invalid fields expand automatically and show errors.
- "View diff" opens a drawer of changed fields vs default/preset; "Reset section" reverts only that section.
- Expert settings toggle lives in section header and app preferences; when enabled, badges "Expert" appear and help text is expanded.

**Stage 4 — Review & Launch**

```
┌─ Review ─────────────────────────────────────────────────────────────────────┐
│ Inputs: Famotidine.sdi (DASH, 48 KB, sha a1b2…) · FOGVIG03_1.zmatrix (7 KB)  │
│ Structure: P121/c1 · cell 12.1 × … · 12 DoF · refs 1,234/3,000 · res 0.82 Å   │
│ Run: 1 GALLOP run × 100 iters × 500 LO steps · 10,000 particles · seed −1    │
│ Hardware: CUDA 0 (auto) · resolved reference+fused · 1.4 GB estimated?        │
│ Restraints: 2 active (1 distance, 1 torsion) · weight mode chisqd            │
│ Outputs: CIF per iteration · best CIF · archive · profile (χ², step 1)        │
│ ⚠ Animation disabled · ⚠ GSAS trust notice acknowledged                      │
│ [ Back ]                                   [Save preset] [Launch run] [Queue]│
└──────────────────────────────────────────────────────────────────────────────┘
```

- Error summary at top if any blockers (should not reach Review with unacknowledged blocking error); warnings listed with checkboxes where acknowledgement is required.
- Primary CTA "Launch run"; secondary "Add to queue"; both disabled without confirmation when blockers exist.
- Pressure-free "What will run" summary; no hidden auto-changes.

#### 4. Runs — live monitor, queue and history

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Runs                                      [Active]  [History]               │
│  ┌─ Active run: Famotidine · run-2026…-3f2a ───────────────────────────────┐  │
│  │ ● Running · GALLOP run 1 of 2 · Iteration 47 of 100                       │  │
│  │ [███████████████████░░░░░░░░] overall 47%                                 │  │
│  │ Phase: Running · LO step 320/500 · best χ² 1,284.3 · elapsed 3m10s         │  │
│  │ ETA ≈ 3m40s (based on last 3 iterations)          [Cancel run] [⋯]       │  │
│  │                                                                           │  │
│  │  Best χ² convergence                        Event timeline               │  │
│  │  ╱╲__/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾                  0───iter 1───iter 47        │  │
│  │                                                       global update at 50│  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
│  Queue: (empty)  — "1 queued run: Verapamil (position 1)" [reorder] [cancel]  │
│  ┌─ History ────────────────────────────────────────────────────────────────┐  │
│  │ [Search…] [All statuses ▾] [All structures ▾]                            │  │
│  │ Name            Status     Best χ²  Time    Backend    Created     ⋯     │  │
│  │ Famotidine #3   Completed  1234.5  4m12s   ref+fused  14:22      [Open]  │  │
│  │ Verapamil #1    Failed     —       1m03s   ref        14:05      [Open]  │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

- Live progress: per-run and overall; local progress only when streamed; honest multi-GPU note; event timeline; collapsible log.
- Cancel: confirmation modal ("Cancel run? Completed iterations will be kept; the current iteration may be lost."); immediate "Cancelling…" status; run becomes Cancelled preserving artifacts.
- After completion a toast/banner appears ("Famotidine run completed · best χ² 1234.5 · View results").
- Queue items show position, settings summary, estimated start/priority, remove/cancel; reorder via drag or up/down buttons (keyboard accessible).
- History: virtualised table, filters, row menu; double-click/enter opens Results; bulk compare selection.

#### 5. Results (single run)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Famotidine · run-2026-12-18-1422-3f2a    ● Completed                        │
│  [Download archive] [Export best CIF] [Duplicate run] [Compare] [⋯]          │
│  ┌─ Best χ² ─────┐ ┌─ With H ──────┐ ┌─ Profile χ² ──┐ ┌─ Elapsed ─────────┐  │
│  │ 1,234.5       │ │ 1,190.2       │ │ 1.02 (ratio)  │ │ 4m 12s · 100 iters│  │
│  └───────────────┘ └───────────────┘ └───────────────┘ └───────────────────┘  │
│  [ Structure ] [ Convergence ] [ Swarms ] [ Profile ] [ Iterations ] [ Files]│
│  ┌─────────────────────────────────────────────┬─────────────────────────────┐│
│  │                                             │ Iteration: [ 100 ▾ / slider ]││
│  │             3D structure viewer             │ [ ] Unit cell  [ ] Show H    ││
│  │          (toolbar: reset, style, export)    │ [ ] Animation (if saved)     ││
│  │                                             │ Best χ² = 1234.5 · seed −1   ││
│  │                                             │ Backend: reference+fused     ││
│  │                                             │ [Provenance ›]               ││
│  └─────────────────────────────────────────────┴─────────────────────────────┘│
│  Provenance drawer (right): inputs, hashes, settings snapshot, log, warnings  │
└──────────────────────────────────────────────────────────────────────────────┘
```

- Tabs are content panels, not rerun triggers; state (selected iteration, plot toggles) is part of the URL/query where useful.
- Partial results: if cancelled/failed after some iterations, show completed artifacts and a banner explaining what exists; disable absent tabs with reason.
- Empty/loading states: skeleton while first result arrives; "Waiting for first iteration…" during prepare; failed pre-run shows error panel.

#### 6. Compare

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ Compare runs                        [Add run ▾]  (2 selected)  [Clear]       │
│ ┌─ Metrics ────────────────────────────────────────────────────────────────┐  │
│ │ Metric            Run A (default)      Run B (quick trial)   Δ           │  │
│ │ Best χ²           1,234.5              2,010.4                −775.9      │  │
│ │ Elapsed           4m12s                0m48s                  +3m24s      │  │
│ │ Particles         10,000               2,000                  −8,000      │  │
│ │ Resolved backend  reference+fused      reference             —            │  │
│ └───────────────────────────────────────────────────────────────────────────┘  │
│ ┌─ Settings diff (grouped, only differing fields) ─────────────────────────┐  │
│ │ PSO › swarms              10          2                        changed   │  │
│ │ Run › iterations          100         20                       changed   │  │
│ └───────────────────────────────────────────────────────────────────────────┘  │
│ ┌─ Convergence overlay (Run A blue · Run B orange) ────────────────────────┐  │
│ │  ... lines ...                                                             │  │
│ └───────────────────────────────────────────────────────────────────────────┘  │
│ ┌─ Structures (side by side, linked rotation ☐) ───────────────────────────┐  │
│ │   [Run A viewer]                    [Run B viewer]                         │  │
│ └───────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

#### 7. Library

- **Presets:** cards/table with name, source (built-in/user), description, changed fields count, modified date; actions use/edit/duplicate/delete/export; importing shows diff.
- **Settings documents:** saved/imported settings files with schema version; upload/import; export; delete.
- **Examples:** catalogue cards (currently Famotidine form B, Verapamil hydrochloride), with programme, ZM count, DoF, description, expected role; "Use example" starts a draft.
- **Archives:** list runs/artifacts across workspaces; legacy `GALLOP_results` reader (read-only list/download from a user-selected folder); restore/export. Empty/error states; no CWD assumption.

#### 8. Help & Docs

- Sidebar within Help: Quickstart, Data preparation, Z-matrix rules, Restraints, Settings reference (searchable, generated), Understanding results, Troubleshooting, Diagnostics/About.
- Diagnostics shows environment versions, GPU inventory, backend resolution, workspace paths, config/env overrides, server address/mode, log download.
- Opens as a normal screen; no dead buttons or external-only content; offline-friendly embedded text (video links optional).

### 4.4 State model and patterns

| State | Where it appears | Visual treatment | Recovery / next action |
|---|---|---|---|
| **Empty** | Start with no runs, Runs history empty, Results before first iteration, Library archives empty | Friendly explanation of what will appear + primary action (New run / example / back to setup) | CTA to create first run |
| **Loading** | Capabilities, parse/validation, run detail, artifact list | Skeletons matching final layout, not spinners over blank pages; progress text for long parses | Automatic; timeout with retry |
| **Validating** | Readiness rail, field blur, parse requests | Subtle inline spinner in field/section; keep previous valid state visible | Automatic |
| **Queued** | Runs monitor/queue, history | Status pill "Queued · position 2"; disabled cancel? (cancel available); reorder | Cancel or wait |
| **Running** | Runs monitor, header badge, Results partial | Animated indeterminate bits only where progress is unknown; numeric progress where known; event timeline | Cancel; navigate away safely |
| **Warning** | Setup, Review, Runs, Results | Amber inline banner/card with explicit acknowledgement where needed; never colour-only | Dismiss/acknowledge or resolve |
| **Error** | File row, field, readiness blocker, run detail | Red icon + specific message + fix action; error summary links to fields; raw details in disclosure | Fix field/replace file/retry/duplicate |
| **Complete** | Run detail, Results, toast, document title | Green status, summary metrics, enabled downloads, clear completion timestamp | View results/download/duplicate |
| **Cancelled / Interrupted** | Run detail/history | Neutral status pill; explain what completed; artifacts retained; failed/interrupted reason | Duplicate/rerun |
| **Offline/disconnected** | Any view during server/tunnel loss | Top banner "Lost connection to local GALLOP server. Retrying…"; cached last snapshot visible, inputs not lost | Reconnect automatically; manual retry; run continues server-side if server is alive |

**Patterns**

- **Inline** for field validation, hints, section summaries, banners tied to content.
- **Drawer** for Review diff, settings diff, provenance, settings import, filters, expert panels, run log; keeps main task context visible.
- **Modal** for destructive confirmations (delete workspace/run, discard draft, cancel run), large picker/preview actions; traps focus, dismiss `Esc`, returns focus to trigger.
- **Toast** for non-blocking confirmations (preset saved, copied, queued, download started, run completed); include a link action ("View results") and stay available in notification log.
- **Tabs** within Results and sidebar panels; do not hide critical validation inside inactive tabs.
- **Notices/banners** for persistent run/environment conditions (backend fallback, GSAS trust, animation cost, multi-GPU progress limitation).

### 4.5 Responsive and desktop considerations

- Designed for desktop: reference 1440×900; functional minimum 1024×700. At <1200 px the Setup readiness rail moves below the main form or into a collapsible summary; at <1024 px navigation collapses to icons and forms become single-column.
- Small screens can monitor a run and download results, but full Setup is best on desktop; no attempt at phone-first layout.
- Large screens: content max-width prevents overlong lines; Results viewer/plots expand to available width; side-by-side compare uses two columns.
- Resizable 3D viewer and charts; chart minimum height 220 px, viewer minimum 360 px; tables scroll horizontally inside their card with sticky headers.
- Browser zoom 200% must reflow without clipping controls or losing focus visibility (WCAG reflow target).
- Support current evergreen browsers (Chromium/Edge, Firefox, Safari); test matrix noted in §8/§9.
- No dependency on browser extensions; works over localhost and SSH tunnel; file upload uses standard multipart.

### 4.6 Keyboard and accessibility flows

- **Skip link** to main content; landmarks (`nav`, `main`, `aside`), one `h1` per screen; logical heading hierarchy.
- **Focus order** follows visual order; focus ring always visible (2 px solid + 2 px offset); modals/drawers trap focus and restore on close; `Esc` closes overlays; `Enter` activates; `Tab` through form controls never jumps unexpectedly.
- **Shortcuts** (discoverable via `?` overlay):
  - `Ctrl/Cmd + Enter` — Launch from Review (when valid).
  - `Ctrl/Cmd + S` — Save preset/draft (does not trigger browser save).
  - `Ctrl/Cmd + K` — Command palette for navigation/actions (optional Phase 3).
  - `Esc` — close drawer/modal.
  - `Alt + ←/→` — move between Setup steps where valid.
  - `R` on Runs — refresh snapshot? (avoid risky single-key shortcuts on forms; keep shortcuts non-destructive and documented).
- **Live run accessibility:** phase/status changes announced via a polite status region; numeric local progress not announced every tick (avoid screen-reader spam). Controls (Cancel) remain keyboard reachable while progress streams. Progress bars have `aria-valuenow/min/max` and text equivalents.
- **Charts and 3D viewer:** each chart has a title/description and a "Show table" toggle providing the same data; keyboard focus and arrow controls for chart selection where practical; 3D viewer has an accessible summary (name, space group, cell, best χ², iteration) and non-visual controls for toggles (unit cell, H, animation play) and download CIF; canvas does not trap keyboard.
- **Colour and status:** never use colour alone; pair with icons/text/borders; focus and error states use shape + label; contrast meets WCAG AA.
- **Motion:** respect `prefers-reduced-motion`; disable non-essential animation; indeterminate progress becomes static text or subtle reduced motion.
- **Forms:** persistent labels (not placeholder-only), explicit units, errors linked via `aria-describedby`, required/optional clearly marked, grouped fieldsets for restraint rows and radio groups; native validation supplemented, not solely relied on.
- **Files:** drag-and-drop has a keyboard-accessible **Browse files** button and input; status announcements for upload results.

### 4.7 Discoverability of advanced settings

- Default Setup shows **Standard** fields only. Each section has an explicit disclosure labelled with content ("Advanced optimiser", "Expert PSO representation", "Expert backend & compilation"), not a vague "More".
- A global **"Show advanced"** toggle (three levels: Standard / Advanced / Expert) expands relevant sections and remembers the preference; the chosen level is reflected in Review ("Advanced settings shown").
- **Default badges and "changed" markers:** each field shows its default value on focus/help and a dot/“changed” chip when modified; section and page summaries count changed fields; "Reset section" and "View diff" are one click.
- A **settings search** in Advanced/Expert finds fields by label, description, or value (e.g. "compile", "inertia", "ASU").
- **Schema-generated help:** summaries and units come from typed settings metadata, keeping help text anchored to implementation; missing descriptions are caught in review/CI.
- **Preset cards** surface the practical choice without hiding what changes; selecting a preset offers preview/diff before applying.

---

## 5. Interaction and UX details

### 5.1 Validation and inline errors

**Validation philosophy:** the typed Pydantic models (`RunSettings`, `RunRequest`, `Restraint`) are authoritative. The browser may show immediate hints, but the server validates the draft and launch request using the same models and returns structured issues with field path, severity, message, and suggested action. The UI renders issues inline next to their fields and surfaces a summary in the readiness rail and Review. Launch is disabled only for blockers; warnings require explicit acknowledgement only when a reasonable user could otherwise be surprised (e.g. GSAS pickle, H-torsion override, legacy settings migration).

**Blocking rules to enforce inline (at minimum):**

| Area | Rule | Message style | Where |
|---|---|---|---|
| Inputs | Required data file missing for selected programme | "Choose a DASH `.sdi` file (or switch programme)." | Data step + readiness |
| Inputs | No Z-matrix files | "Add at least one `.zmatrix` fragment file." | Data step + readiness |
| Inputs | SHELX needs `.hkl` plus `.cif` or `.ins` | "SHELX requires a `.hkl` file and either a `.cif` or `.ins` for cell and space group." | Data step file roles |
| Inputs | File unreadable / parse error | "Could not read `<name>`: <reason> (line N)." | File row + summary |
| Inputs | Unsupported extension/role | "`.xyz` is not a supported input for TOPAS; supported: …" | File row |
| Programme | Profile χ² only available for DASH; step ≥ 1 | Disable toggle off for non-DASH with explanation; inline step error | Data step |
| GSAS | `.gpx` pickle warning | Inline notice; acknowledgement required at Review | Data step/Review |
| Structure | Name blank is allowed (derived); invalid characters sanitised; duplicate name warns | Preview slug; non-blocking warning | Structure step |
| Structure | Temperature < 0 | "Temperature must be 0 (unknown) or a positive Kelvin value." | Structure step |
| Structure | H-removal requested while ZM has H-defined refineable torsions | Blocking choice card: include H for this run / cancel and regenerate | Structure step + readiness |
| Run plan | `n_GALLOP_runs`, `n_GALLOP_iters`, `n_LO_iters` must be positive integers | "Must be at least 1." | Settings field |
| Run plan | Seed must be −1 or ≥ 0 | "Use −1 to randomise or a non-negative integer." | Settings field |
| LR / schedule | `lr`, `mult` > 0; `n_cooldown` ≥ 0 and ≤ `n_LO_iters`; for 1cycle: ≥ 2 and < `n_LO_iters`; conditional display of cooldown | Specific constraint message from validated model | Settings field |
| LR mode | Manual lr required and > 0 when find-lr off; find-lr mode disables manual lr | Clear toggle behaviour, no stale hidden value | Settings field |
| Calculation | 0 < reflection % ≤ 100; 0 ≤ cutoff ≤ 100; PO axis exactly three integers | "Enter three integer Miller indices (e.g. 0, 0, 1)." | Settings/Calculation |
| Restraints | Field count by type (distance 2 atoms; angle/torsion 4 atoms), atom labels non-empty and resolved when possible, value numeric with expected unit, weight > 0 | Row-level error with highlighted cell; count/format hint | Restraints editor |
| Restraints | Duplicate/conflicting rows, unknown atom labels | Warning or error depending on resolvability; unknown labels block if not resolvable | Restraints editor |
| Hardware | Device string valid; multi-GPU requires ≥ 2 valid selected devices; weights non-negative and sum to 100; selected devices present on host | "Percentages must total 100% (currently 95%)." / "GPU 1 is not available on this host." | Hardware fields + readiness |
| Hardware | Explicit backend/geometry/intensities request incapable on host (e.g. fused without CUDA/Triton, compile disallowed) | "Fused intensities need CUDA and Triton; choose Auto or Reference." | Hardware/Review |
| PSO | `n_swarms`, `swarm_size`, frequencies ≥ 1; randomise % 0–100; inertia bounds ordered, non-negative; vmax > 0; clamp fraction in (0,1] | Specific field errors | PSO/Expert fields |
| PSO | Frequency larger than total iterations | Warning: "This event will never trigger in 100 iterations." | Settings field |
| Working copy | Saving/importing settings schema invalid or unsupported version | "Settings file doesn't match this version: <field path/reason>." | Import drawer |
| Storage | Workspace not writable / disk space | Banner before launch with path and fix guidance | Global/Review |

**Error presentation checklist:**
- Always state **what happened**, **why** (if known), and **what to do next**; do not show raw exception text as the primary message.
- Group field errors; show a summary at the top of Review that scrolls/focuses the first error when clicked.
- Preserve user input after any validation/server error; never clear a form on failure.
- Include request/correlation context for server errors without exposing secrets; raw traceback/log accessible in Diagnostics or error details.

### 5.2 Sane defaults and progressive disclosure

**Defaults:** derived directly from `RunSettings` / packaged `Default.json`. The initial defaults snapshot to preserve (when the new UI ships) is:

| Section | Key defaults |
|---|---|
| Run | 1 GALLOP run; 100 iterations; seed −1 (randomise); device auto; no particle split |
| Structure | temperature 0 K; ignore H atoms on |
| Calculation | PO off, axis (0,0,1); 100% reflections; include DW factors on; correlation cutoff 20% |
| Local optimiser | Adam; 500 LO steps; find LR on; auto multiplication factor on (mult 0.75); lr 0.05; 1cycle schedule; cooldown 100; loss sum; torsion shadowing off (Z′=1, shadow iters 10); restraint weighting chisqd; no restraints |
| PSO | 10 swarms × 1,000 particles; global update off (freq 100); randomise worst off (0%, freq 101); c1=c2=1.5; inertial ranked (0.4–0.9); limit velocity on, vmax 1.0; representation angles; quat/haar/ASU on; PERM off; clamp 0.10 |
| Backend | auto; no geometry/intensity override; block size 128; compile allowed, default mode |

- Show a **"Default"** hint on fields (hover/inline) and a **"Reset"** affordance; never duplicate defaults in frontend code — fetch schema metadata from the server.
- Changing a parent toggle must not silently destroy a hidden child value in a way that reappears unexpectedly (e.g. turning find-LR off/on keeps a sensible previous manual value or default, and Review shows the effective values). The lane already fixes several stale-value bugs here; the new model should make effective values explicit.
- **Progressive disclosure levels:**
  - **Standard (default):** data + fragments, identity/H handling, run count/iterations/seed, device/GPU selection, swarms/particles, optimiser, learning-rate mode, reflection %, restraints, common PSO controls.
  - **Advanced:** loss, schedule/cooldown, torsion shadowing, global update, randomise worst, inertia/velocity, PO, DW, cutoff, memory warm-up, MDB, profile step.
  - **Expert:** PSO representation flags, backend/compile/block controls; hidden behind explicit disclosure and clearly explained; env overrides shown read-only in diagnostics.
- **Presets vs defaults:** presets show a diff preview and a changed-fields count; applying a preset is reversible (undo toast or explicit Apply); "Library default" always returns to canonical defaults.

### 5.3 Live progress, status, cancel, and restart

**Run lifecycle (explicit UI states):**
`Queued → Preparing (load/parse inputs, build structure, resolve backend) → Learning rate (if enabled) → Running (per GALLOP run, per iteration, local steps) → Finalising (write archive/manifest) → Completed / Failed / Cancelled / Interrupted`.

**Monitor elements:**
- **Overall progress:** weighted blend of completed GALLOP runs and iterations and (when streamed) local step fraction; use labeled stages rather than one misleading bar. Show "GALLOP run 1 of 2 · Iteration 47 of 100 · LO step 320/500".
- **Local progress:** throttled updates (e.g. a few Hz; server-side) with current minimum χ²; avoid rerendering full page; display "updated 0.4 s ago" only if stale.
- **Best χ²:** current best for the active GALLOP run and across runs (if applicable); sparkline and full convergence chart in Results.
- **Event timeline:** markers and log lines for global update, torsion-shadowing removal at configured iteration, randomise-worst events, and learning-rate completion; no need to parse the old text suffixes.
- **Elapsed and ETA:** elapsed from start; ETA only after at least two completed iterations or clear progress samples; show rounded approximate range ("≈ 4–6 min remaining"); learning-rate and prepare phases show "estimating…" without fake ETA. Multi-GPU aggregate ETA based on iteration times.
- **Warnings:** backend fallback and other Runner warnings appear as persistent inline alert bars and in the log, not lost in transient toasts.
- **Logs:** live collapsible log tail with levels and timestamps; download full log from Results/Diagnostics.

**Cancel:**
- Available whenever a run is queued or active; queued cancellation is immediate; active cancellation asks for confirmation (unless user chose "don't ask again" in app prefs) explaining that completed iterations are kept.
- The server requests cancellation through the supervised worker process (cooperative flag where possible, controlled termination if stuck), releases GPU resources, writes a final status/log/manifest, and preserves artifacts from completed iterations. No `pkill`/shell process matching.
- Cancelling must never mutate the draft or inputs; the cancelled run remains inspectable and downloadable.

**Restart / duplicate:**
- **Rerun from snapshot:** creates a new run record from the exact stored request/inputs; no silent state reuse.
- **Duplicate and edit:** opens a new draft prefilled from the run snapshot (settings + launch options) so the user can modify before launching; helpful after failure/OOM or for parameter exploration.
- **Retry failed** is a shortcut to duplicate with same settings, with clear new run ID.

**Pause:** not offered in the MVP (GPU optimisation checkpointing would be a new scientific feature and can cause confusing partial state). Copy states this explicitly in Help if users ask.

### 5.4 Queue, history, and comparison

- **Queue:** default one active compute run at a time; "Add to queue" appends with position and summary. Users can cancel queued items or reorder; starting a new run while one is active offers "Queue" or "Replace active" (destructive only with confirmation; replace cancels current). A queued item's settings/input snapshot are taken when queued or at start—state which in UI ("inputs snapshotted at queue time").
- **History:** persistent across sessions and refreshes; columns as above; filters: status, structure, data programme, date range, workspace, backend; full-text search on name/id; sorting; pagination/virtualisation. Delete removes run folder after typed/confirm acknowledgement; export manifest before delete prompt.
- **Compare:** selection cart accessible from History and Results; allows different structures with warning; compares effective settings (not only UI-visible fields), metrics, convergence, structures, profile (when same data); export comparison summary (JSON/CSV) optional.
- **Workspace archive:** a run can be "archived" (hidden from default history) if needed; no requirement in MVP.

### 5.5 Notifications and ETA patterns

- In-app toast when a run completes/fails/cancels, with "View results"; persistent indicator in header status pill and browser tab title ("GALLOP — running 47%" / "GALLOP — run complete").
- Optional browser Notification API opt-in (permission requested only after user enables in preferences), useful for long runs in background tabs; off by default.
- No sound by default.
- ETA copy patterns: "Estimating…", "≈ 3–5 min remaining (from 3 iterations)", "No reliable estimate yet"; never a precise countdown that jumps wildly. If rates change, label "updated".
- Completion summary toast includes best χ² and elapsed; failure includes short cause and "Open run". Respect reduced-motion and screen-reader announcement rules.

### 5.6 Preserving/restoring state and preventing accidental data loss

- **Server-side draft:** every change is saved (debounced) with a version number; browser refresh, tab close, or server restart restores the draft and step. A small "Saved" indicator confirms persistence; offline/disconnected edits show error and keep local unsaved state visible.
- **URL state:** workspace, Setup step, selected run, Results tab, iteration, compare IDs encoded in the route; deep links restore context.
- **Active runs survive navigation and refresh:** runs execute in a supervised process independent of the browser; reconnect shows current snapshot/events without restarting.
- **Multi-tab conflict:** draft saves carry a version/ETag; if another tab changed the draft, show a non-destructive banner "This draft changed in another tab" with Reload or Keep local copy options (not silent overwrite). Active run viewing is read-only and safe in multiple tabs.
- **Destructive confirmations:** discard draft, replace active run, delete run/workspace, clear uploads, reset section (unless undoable toast), overwrite preset, import settings that replace current draft.
- **Before-unload warning:** only if local changes are unsaved and cannot be saved immediately; routine navigation/reload should not lose data, so avoid intrusive confirmations.
- **Immutable run snapshots:** deleting/editing a draft or upload after launch cannot alter the run; deleting an upload only affects future runs. Run folder is kept until explicitly deleted or a user-configured retention policy runs (with preview).
- **Presets/settings:** saving uses explicit name + overwrite confirmation; export downloads a complete document; local UI preferences (theme, density, panel state, "show expert") are the only things stored in browser storage.

### 5.7 GPU, OOM, and backend fallback clarity

- **Before launch:** Hardware card and Review show `requested backend` vs `resolved backend`, device(s), Triton availability, compile allowed/available, and reasons for automatic resolution (e.g. "CPU device → reference"). If the user selects an explicit backend that is unavailable, validation blocks with the exact unsatisfied condition and a one-click "Use Auto".
- **During run:** any automatic fallback from fused/compile or multi-GPU (e.g. Triton construction/warm failure, insufficient GPUs) emits a persistent warning banner, logs an entry, and is recorded in manifest/provenance. Results later display the backend actually used; Compare shows backend differences.
- **OOM recovery panel:**
  - Title: "GPU ran out of memory" (native `torch.cuda.OutOfMemoryError` or message-classified runtime error); non-OOM errors get "Optimisation failed" with cause.
  - State: completed iterations preserved; artifacts downloadable.
  - Concrete actions with explanation and, where possible, estimated trade-off:
    - Reduce total particles (link to field with current value).
    - Reduce reflection percentage (link).
    - Enable memory-friendly warm-up (link + honest note: front-loads allocation at a small start-up cost; does not change backend).
    - Run on CPU or single GPU (if multi was used); reducing GPU split? (multi split across GPUs can alter per-GPU memory; link to hardware).
    - Duplicate with suggested changes (prefills new draft, highlights changes; never auto-launches).
  - Raw error text is in a collapsed "Details" disclosure and copied into log; no instruction to "Reset GALLOP".
- **Unknown runtime errors:** show a structured error with source phase (prepare/LR/optimise/finalise), retained inputs/results, a log tail, and "Duplicate run"/"Report issue" actions (include diagnostics copyable text; no automatic telemetry).
- **Memory warm-up clarity:** copy explains it is a best-effort warm-up evaluation that may reduce peak/allocation issues at the cost of a slower start, distinct from backend/compile selection; name and tooltip reflect real behaviour.
- **Multi-GPU:** show aggregate progress and a note "Per-GPU local progress is not streamed in multi-GPU mode"; show resolved devices/weights; if Runner falls back to single device, state why prominently.

### 5.8 Restraint authoring ergonomics

**Problems today:** comma-separated strings, separate "use"/"count" controls, late parse errors, no atom-name assistance, ambiguous angle field count, typed `Restraint` contract already exists in settings but is not used by UI widgets.

**New model:**
- Restraints are a structured list stored in `RunSettings.optimiser.restraints` (using the existing typed union `DistanceRestraint | AngleRestraint | TorsionRestraint`), not strings in a separate UI model. The UIState string representation is retired (migration decision in §9.4).
- Editor as a table/card list with type tabs or type selector per row:
  - Columns: enabled checkbox (or implicit enabled rows), type, atom labels (2 for distance, 4 for angle/torsion), target value + unit, weight, row actions (duplicate/delete).
  - Atom labels use autocomplete from the atom names of loaded fragments; labels also allowed as indices? The current contract accepts `int | str` and optional `zm1..zm4`; the UI supports atom labels as primary and exposes ZM index selectors only if required (advanced). Unknown labels are flagged, and the row explains whether it resolves.
  - Value units: Å for distance, degrees for angle/torsion; labels in header/placeholder; numeric validation; weight > 0.
  - Inline error summary inside the row; no separate obscure "number of restraints" field; adding a row appends empty row and focuses first atom field.
  - Empty state explains "No restraints — click Add restraint to constrain bond lengths, angles, or torsions", with a link to the restraints guide and example rows.
  - Weight type selector (`chisqd`, `min_chisqd`, `constant`) in the section header with explanation of how it scales penalties relative to χ².
  - Guardrail warnings: e.g. distance target far outside expected covalent range (if domain ranges available? only if provided; avoid inventing scientific validation—use explicit non-blocking sanity hints only if approved); duplicate rows.
  - Import/export: the settings document's `optimiser.restraints` round-trips; importing legacy comma strings produces a preview of parsed rows and rejects invalid rows with line references.
- Availability: the editor lives in Structure; Review summarises active count by type ("2 restraints: 1 distance, 1 torsion"); Results provenance lists them.

### 5.9 File provenance and output naming

- **Input provenance:** every uploaded/example file gets a record: original filename, stored name, role, size, SHA-256, upload timestamp, source (upload/examples/legacy), encoding/parse status. Example files point to packaged paths with hashes; Z-matrices sorted deterministically. The Review and Results provenance drawer show these.
- **Snapshot:** at launch, inputs are copied into the run's `inputs/` (or hard-linked content-addressed store with manifest; semantics: immutable), and the exact RunSettings/LaunchOptions are written to `settings.json`/`request.json`. If an upload is later changed/removed, the run remains reproducible.
- **Naming:**
  - Display name: original structure name with spaces preserved in UI.
  - Filesystem slug: safe ASCII/Unicode-normalised slug (spaces → hyphens or underscores, unsafe chars removed) plus run id; never strip all spaces indiscriminately from display labels (fixes old filename mangling).
  - Run folder: `runs/<YYYYMMDD-HHMMSS>-<slug>-<shortid>/`.
  - Best CIF: `<slug>_best_iter_<n>_chisqd_<value>.cif` or `<slug>_best.cif` plus iteration inside comments/header; per-iteration CIFs `<slug>_iter_<NNN>_chisqd_<value>.cif`.
  - Archive download name: `<slug>_run_<run-index>_<YYYYMMDD-HHMM>.zip` or `<slug>_results_<run-id>.zip`; unique, bounded length, no collision; retain readable structure name.
  - Animation: `<slug>_iter_<NNN>_animation.html`; plots exported as `<slug>_iter_<NNN>_<plot>.png/svg/csv`.
- **Manifest:** contains all of the above, effective settings, resolved backend/device, versions, timestamps, outcome, warnings, artifact index with sizes/hashes. The archive is self-describing.
- **Cleanup:** only run-scoped temporary files are cleaned; never a CWD-wide glob; workspace cleanup is explicit or policy-driven.

### 5.10 Error and empty-state copy patterns

Use consistent, plain language; put scientific terms in context; never blame the user; always offer a next step.

| Pattern | Example |
|---|---|
| Missing input | "Add a DASH `.sdi` file to continue. DASH Pawley outputs usually include `.sdi`, `.hcv`, `.tic` and `.pik`." |
| Invalid field | "Cooldown must be between 2 and 499 iterations for the 1cycle schedule (LO steps = 500)." |
| Conflict | "This Z-matrix defines torsions through hydrogen atoms, but H removal is on. Include H for this run, or regenerate the Z-matrix and cancel." |
| Incapable backend | "Fused intensities require a CUDA device with Triton. This host is CPU-only — switch to Auto or Reference." |
| OOM | "GPU ran out of memory during local optimisation. 62 iterations were completed and are available. Reduce total particles or reflection percentage, enable memory-friendly warm-up, or switch to CPU/single GPU." |
| Empty history | "No runs yet. New runs and completed archives will appear here, with settings, metrics, and downloads." |
| Empty results | "Waiting for the first completed iteration. Structure, convergence, and profile views will appear as soon as results are available." |
| Cancelled | "Run cancelled after 62 iterations. Completed results are preserved below." |
| Disconnected | "Lost connection to the GALLOP server. Reconnecting… Your draft is saved on the server." |
| Profile unavailable | "Profile χ² and profile plots are available for DASH data only. This run used GSAS-II." |

---

## 6. Visual design direction

### 6.1 Design principles

1. **Calm precision, not dashboard noise.** White/neutral canvas, one confident accent, dense-but-breathable information, subtle borders instead of heavy shadows or gradients. The UI should feel like a modern instrument panel, not a marketing site.
2. **Scientific legibility.** Numbers, filenames, and units use tabular numerals and monospace accents; labels are explicit; χ²/profile/DoF terms are explained in context.
3. **Colour carries meaning, never alone.** Status and plot series use colour plus text/icon/line style; colour-blind-safe data palette; both light and dark themes meet contrast targets.
4. **The data is the hero.** The structure viewer, convergence curve, and best χ² are the visual focus of Results; chrome recedes.
5. **Motion explains, never decorates.** Short transitions for drawers/toasts, live numeric updates, and deterministic chart updates; respect reduced-motion.
6. **Consistency over novelty.** Shared tokens/components across Setup, Runs, Results, Help; no per-screen bespoke styling.

### 6.2 Colour and design tokens

**Light theme**

| Token | Value | Use |
|---|---|---|
| `canvas` | `#F4F6FA` | App background |
| `surface` | `#FFFFFF` | Cards, forms, tables |
| `surface-muted` | `#EEF2F7` | Inset panels, table headers |
| `border` | `#D6DEE9` | Default borders/dividers |
| `border-strong` | `#B3C0D1` | Emphasised/active borders |
| `text` | `#0F172A` | Primary text (contrast ≥ 16:1 on surface) |
| `text-secondary` | `#475569` | Body secondary (~7.4:1) |
| `text-muted` | `#5B677A` | Captions/hints (~5.0:1 on white; verify on canvas) |
| `primary` | `#1D4ED8` | Primary buttons, links, active nav |
| `primary-hover` | `#1E40AF` | Hover/pressed primary |
| `primary-subtle` | `#EAF2FF` | Selected rows, soft highlights |
| `on-primary` | `#FFFFFF` | Text/icons on primary |
| `accent-teal` | `#0F766E` | Secondary scientific accent (calculated/profile, successes) |
| `success` / subtle | `#15803D` / `#ECFDF3` | Completed, valid |
| `warning` / subtle | `#B45309` / `#FFFBEB` | Warnings, fallback notices |
| `danger` / subtle | `#B91C1C` / `#FEF2F2` | Errors, destructive actions |
| `focus-ring` | `#2563EB` | 2 px outer focus ring, paired with 2 px offset |

**Dark theme**

| Token | Value | Use |
|---|---|---|
| `canvas` | `#0B1120` | App background |
| `surface` | `#111A2B` | Cards, forms |
| `surface-muted` | `#172238` | Inset panels/table headers |
| `border` / strong | `#2A3850` / `#3E506C` | Dividers/borders |
| `text` / secondary / muted | `#F1F5F9` / `#CBD5E1` / `#94A3B8` | Text hierarchy (verify contrast on surfaces) |
| `primary` / hover | `#60A5FA` (text/icons) / button fill `#2563EB` with `#FFFFFF` | Actions and links |
| `primary-subtle` | `#1E2E4A` | Selected states |
| `accent-teal` | `#2DD4BF` | Secondary scientific accent |
| `success` / warning / danger | `#4ADE80` / `#FBBF24` / `#F87171` | Status text/icons, with dark fills |
| `focus-ring` | `#93C5FD` | Visible focus on dark |

**Data/plot palette (colour-blind-safe, light/dark adjusted for luminance):**

| Series | Light hex | Meaning |
|---|---|---|
| Observed | `#0072B2` | Observed profile |
| Calculated | `#D55E00` | Calculated profile / model |
| Residual | `#64748B` | Residual trace (bar/line) |
| Run A / best | `#0072B2` | Comparison run 1 / best highlight |
| Run B | `#D55E00` | Comparison run 2 |
| Run C | `#009E73` | Comparison run 3 |
| Run D | `#CC79A7` | Comparison run 4 |
| Accent / markers | `#E69F00` | Event markers / highlights |
| Grid/axis | `#DDE5EF` light / `#26334B` dark | Chart chrome |

- Plot series also use line styles/markers (solid/dashed/dotted, shapes) and direct labels; legend is interactive and never the sole identifier.
- Status colours are validated for AA contrast; semantic pairs (`danger` text on `danger-subtle`, etc.) are provided as component tokens.

### 6.3 Typography

- **UI typeface:** Inter (bundled or system fallback stack: `Inter, "Segoe UI", system-ui, -apple-system, sans-serif`). If bundling fonts is undesirable for size, use system UI fonts; do not fetch CDN fonts.
- **Numeric/technical typeface:** monospace stack (`"IBM Plex Mono", "SFMono-Regular", Consolas, monospace`) for filenames, hashes, seeds, cell parameters and dense numeric tables, with tabular figures enabled (`font-variant-numeric: tabular-nums`).
- **Scale:** 12 px caption/helper; 13 px dense table/meta; 14 px base body/controls; 16 px section lead; 20 px card/section heading; 24–28 px screen title; 28–32 px metric value. Line height 1.4–1.6; body line length 60–80 characters.
- **Weights:** 400 body, 500 labels/controls, 600 headings, 600–700 metric emphasis. Avoid all-caps long labels; small caps/uppercase only for short badges with letter-spacing.
- **Scientific notation:** write χ² consistently (with a tooltip "chi-squared"), use proper minus/Å/° symbols, and keep units adjacent to labels ("Temperature (K)", "Weight", "Å", "°"). Never let a value be ambiguous about units.

### 6.4 Spacing, layout and density

- Base unit 4 px; layout spacing steps 4/8/12/16/24/32/48. Card padding 20–24 px; gap 16–24 px; form row gap 16 px; field internal height 36 px; table row height 36 px comfortable (32 px compact option).
- Reference viewport 1440×900; content max-width 1440 px; 12-column grid, 24 px gutters; card radius 8 px, control radius 6 px, status pills fully rounded; border 1 px; shadow only on overlays (`0 8px 24px rgba(15,23,42,0.12)`).
- Setup: 8/4 split (form / sticky readiness). Results: main panel with optional 320–360 px provenance drawer; Compare: two- or three-column cards with synchronized row heights where practical.
- Density toggle (Comfortable default / Compact) in app preferences for experienced users; persisted locally.
- Avoid nested scroll areas where possible; tables scroll horizontally within cards; long logs fixed-height with scroll and "open full log".

### 6.5 Iconography and visual hierarchy

- Line icon set (e.g. Lucide-style) at 16/20 px, 1.5–2 px stroke, consistent semantics: database/file, fragment/molecule, sliders, GPU/chip, play, stop/cancel, queue, chart, cube, download, compare, info, warning, error, help.
- Custom scientific glyphs for χ²/summary metrics, structure viewer, profile/residual where needed; keep style consistent. Icons always paired with text labels in primary navigation and actions; icon-only buttons have tooltips and accessible names.
- Hierarchy per screen: one page title (h1) → section cards with clear header → field labels/value → helper text/caption. Primary action per screen uses the primary button style; destructive actions use danger styling and are never adjacent to primary without spacing. Status uses pill + icon + text. Metrics use large tabular numerals with muted labels and definitions available.
- Badges: `Default`, `Changed`, `Expert`, `Experimental` (TOPAS/SHELX), `Fallback`, `Legacy`. Keep labels concise and explained.

### 6.6 Charts, plots and structure viewer integration

- **Chart chrome:** consistent grid/axis/tick styling, units in axis titles, legend placement above or beside, hover crosshair/tooltip with exact values, zoom/pan/brush where useful, reset view, download PNG/SVG/CSV, and a "Show data table" toggle for accessibility. Empty/loading/error states inside chart cards. No chart relies on hover only.
- **Convergence (best χ² vs iteration):** primary line; optional log y-axis toggle; markers for event iterations; selected iteration highlight; comparison overlays with direct labels; x-axis toggle iteration/time.
- **Swarm distribution:** single-axis strip/violin per subswarm with jitter/canvas rendering; highlight best particle and overall best; tooltip index/value; downsampling for very large particle counts with note and full CSV export; optional log χ² scale.
- **Profile:** two stacked panels (observed/calculated and ΔI/σ) sharing x-axis (2θ); synced zoom; residual bars or line; metric tiles above (χ²_int, χ²_prof, ratio to Pawley); observed/calculated legend with line styles; export.
- **Learning-rate sweep:** raw loss vs learning rate and normalised/rescaled diagnostic side-by-side (or tabs on narrow widths); chosen point highlighted; guide lines as current diagnostic; values displayed.
- **Structure viewer:** 3Dmol.js embedded in a responsive container, minimum 420×360; toolbar overlay with reset view, unit cell toggle, hydrogens toggle, style selector (sphere/stick/cartoon-lite for framework), labels toggle if useful, snapshot, fullscreen, download CIF; animation bar (play/pause/frame/speed) when trajectory exists. Default hides H for clarity as today, but toggle persists. For side-by-side comparison, optionally link camera rotation; otherwise independent. Accessible fallback: cell/space group summary + download CIF + text description of best χ²/iteration.
- **Interaction latency:** charts decimate/downsample server-side; redraws throttled; no chart re-layout on every local progress tick; full-resolution data fetched on demand/export.

### 6.7 Micro-interactions and motion

- Durations 120–180 ms for hover/focus/expand, 200–240 ms for drawer/modal enter/exit, ease-out; no bouncing or attention-seeking motion in a scientific work context.
- Toasts slide/fade in, auto-dismiss for success after 5–8 s but remain in a notification log; errors persist until dismissed or resolved.
- Live values (best χ², elapsed, progress) update without layout shift; use fixed-width/tabular numerals and reserved space; animate progress bar width smoothly but not elaborately.
- Drawer/modal focus management and scroll lock; subtle backdrop.
- Loading skeletons mirror content shapes; avoid endless spinners for operations expected to complete quickly.
- Respect `prefers-reduced-motion`: remove transforms/animations, use opacity only and instant state changes; animations of the 3D structure are user-initiated (Play) and can be paused.

### 6.8 Accessibility and WCAG considerations

- Target **WCAG 2.2 AA** across primary screens; verify all tokens for contrast (normal text ≥ 4.5:1, large text ≥ 3:1, UI components/focus ≥ 3:1).
- Full keyboard operability (no hover-only menus; drag-and-drop has button alternative; reorder queue has keyboard controls); visible focus indicators; no keyboard traps.
- Semantic HTML landmarks, headings, labels, `aria-live` for status changes; form errors programmatically associated; autocomplete attributes on relevant inputs; adequate touch/click target sizes (≥ 24×24 CSS px, primary controls 36+).
- Don't rely on colour to communicate status or chart series; provide text/icon/shape alternatives and data tables.
- Respect text zoom/reflow at 200% and 320 px equivalent; avoid fixed-width dialogs that clip; allow scrolling inside overlays.
- Charts/canvas: provide textual summaries and downloadable data; structure viewer controls are real accessible buttons with names; canvas not focus-trapped.
- Motion: reduced-motion support; user-initiated 3D animation only; no auto-playing sound.
- Error prevention and recovery: confirmations, reversible actions where possible, clear error text, no time-limited interactions except explicit cancellations.
- Test plan includes automated axe checks on key routes plus manual keyboard/screen-reader spot checks (NVDA/VoiceOver) before parity gate.

### 6.9 Example component specifications (design specs, not code)

| Component | Spec |
|---|---|
| **Primary button** | Height 36 px (large 40 px), radius 6 px, fill `primary`, text `on-primary` 14 px/600, horizontal padding 16 px; hover `primary-hover`; focus 2 px `focus-ring` + 2 px offset; disabled 40% opacity with cursor not-allowed; loading shows inline spinner + label unchanged width; icon 16 px leading. |
| **Secondary / ghost button** | Secondary: surface fill + 1 px `border-strong`, text `text`, hover `surface-muted`. Ghost: transparent, hover `surface-muted`, used in toolbars/rows. Destructive: `danger` text/border or solid danger for irreversible modal confirm. |
| **Text field** | Label above (13 px/500) with optional unit and help icon; input height 36 px, radius 6 px, 1 px `border`; padding 8–10 px; focus ring; helper text 12 px `text-muted`; error text 12 px `danger` with icon and `aria-describedby`; invalid border `danger`; changed marker as small dot/“Changed” chip near label; default value shown in helper/placeholder when empty only as hint. |
| **Select / segmented control** | Height 36 px; chevron icon; search for long lists; segmented control height 32–36 px with selected segment `primary-subtle` + `primary` text/border; keyboard arrow navigation; radio cards for programme/device choices with title + required-files/description. |
| **Stepper** | Horizontal 4-step bar: Step number circle, title, optional status (complete/current/blocked); completed steps clickable; current highlighted; blocked steps show warning icon and tooltip; collapses to compact progress text on narrow widths. |
| **Card / section** | Surface background, 1 px `border`, radius 8 px, padding 20–24 px; header with title 16 px/600, optional description, right-aligned actions; collapsible sections show chevron + summary of hidden values; changed/default chips in header. |
| **Readiness panel** | Sticky right column card; sections: checks list with icon+text (passed/warning/blocked), "Planned run" summary (definition list), primary Continue/Launch button; blocked state lists clickable issues that scroll/focus fields; collapses to a top summary bar on narrow widths. |
| **Restraint row editor** | Table/grid card; header row labels/units; each row is a fieldset with type label, atom inputs with combobox suggestions, numeric value+unit, weight, row action buttons; error message under row; "Add restraint" button; keyboard tab order through fields; duplicate/delete expose undo toast where safe. Unit tests for validation; no comma-string parsing UI. |
| **Status pill** | Height 24 px, radius full, icon 14 px + text 12 px/600, semantic pair (e.g. `success` on `success-subtle`; `warning` on warning subtle; `danger`; neutral for queued/cancelled; primary for running). Include text, never colour-only. |
| **Progress bar** | 8 px track `surface-muted`/border, fill `primary` (success when complete, danger when failed); optional segments for phases; always paired with text progress (iterations/local steps) and `aria-valuenow`; indeterminate state uses subtle moving bar respecting reduced motion (or text-only). |
| **Stat tile** | Label 12–13 px muted, value 24–28 px/600 tabular numerals, optional unit and delta/secondary line, optional tooltip definition and sparkline; consistent minimum height; loading skeleton matches shape. |
| **Data table** | Sticky header, 36 px rows (compact 32 px), zebra optional off, tabular numerals right-aligned for numeric columns, left for text, row hover, sort indicator, keyboard row selection, empty state row, pagination/virtualization, export CSV action, row menu with accessible labels. |
| **Chart card** | Title + subtitle/metrics area, chart canvas, legend toggle, toolbar (zoom reset, show table, download SVG/PNG/CSV), empty/loading/error overlays; responsive minimum height 220 px. |
| **Drawer** | Right-side 400–480 px (or 60% max on small screens), overlay with focus trap, header title + close, scrollable body, footer actions; used for provenance, diffs, import, logs; Esc closes and focus restores. |
| **Modal** | Centered max 520–640 px, title, body, footer buttons (destructive on right with clear label), focus trap, Esc/cancel, no nested scroll traps; used for confirmations and critical choices (H-torsion, GSAS acknowledgement, cancel run). |
| **Banner/notice** | Full-width within content or card, icon + title + body + optional action/dismiss; info/neutral, warning amber subtle, danger red subtle, success green subtle; persistent for run/runtime conditions; never toast-only for actionable warnings. |
| **File dropzone + role table** | Dropzone with dashed border, icon, "Drop files or Browse", accepted types per programme; after upload, role rows show filename, role dropdown/chip, size, status/error, remove; keyboard-accessible browse button; upload progress per file; provenance details (hash) in expandable row/drawer. |
| **Toast** | Bottom-right stack (max 3 visible), icon + message + action link + close; auto-dismiss success after 5–8 s; errors persist until dismissed; announced politely; not used for field validation. |
| **Log viewer** | Monospace 12–13 px, line numbers optional, level chips, timestamp, search/filter, auto-scroll toggle (pauses on manual scroll), download full log; fixed height with clear boundary. |

---

## 7. Lightweight architecture and product requirements

### 7.1 Product requirements (technology-neutral)

The new app must:

1. Launch from a single command (`gallop-ui`) with optional host/port/no-browser/token arguments; default loopback only; works in local, remote/SSH-tunnel, and notebook/cloud-tunnel environments.
2. Run as a local Python server + static browser client. No Node or network access at runtime; all fonts/scripts/styles/viewer assets vendored and served locally.
3. Keep `import gallop` free of UI dependencies; remain an optional extra; do not weaken existing core/API/import boundaries.
4. Use the existing typed science contracts (`RunSettings`, `RunRequest`, `RunResult`, `RunSummary`, `Restraint`, `Runner`, `Reporter`, multi-GPU backend) as the single source of truth; do not duplicate the run loop, optimiser logic, CIF writer, or backend selection in the UI.
5. Run each computation in a supervised process independent of the HTTP server/browser, streaming progress through `Reporter`, supporting cancellation and clean device release without shell process-killing hacks.
6. Persist workspace drafts, run history, artifacts, presets, and settings server-side; writes only under configured workspace/user directories, never CWD.
7. Expose a typed, versioned API with OpenAPI schema and generated TypeScript types; validation responses are structured and field-addressable.
8. Stream lightweight events/series on demand (no giant arrays per update), with snapshot/reconnect semantics.
9. Serve/validate all four data programmes and both examples at parity, including profile χ², restraints, animations, learning-rate search, multi-GPU and fallback paths.
10. Provide clear differentiation between local/remote modes, loopback safety, and optional token access for non-loopback bind.
11. Package cleanly for Windows, Linux, and Anaconda environments using existing install paths (pip/uv/`installer.bat`), with offline assets and a reproducible static build.
12. Be testable headlessly without a GPU or browser (API/contract/unit) and with a real browser for critical flows (Playwright), with optional GPU-marked tests.

### 7.2 High-level architecture

```
┌──────────────────────────────────────────────┐        ┌───────────────────────────────────────────┐
│ Browser SPA (React + TypeScript, Vite build) │        │ Optional desktop wrapper later             │
│  Screens, design system, charts, 3Dmol.js    │        │ (not MVP; browser-first)                  │
└───────────────┬──────────────────────────────┘        └───────────────────────────────────────────┘
                │ REST/JSON + SSE over localhost/tunnel
┌───────────────▼──────────────────────────────┐
│ Python local server (FastAPI + Uvicorn)       │
│  • routes / OpenAPI / static asset hosting    │
│  • workspace store (filesystem + manifests)   │
│  • draft validation using typed config models │
│  • preset/settings library                    │
│  • run queue/registry + job supervisor        │
│  • SSE event broker / snapshot cache          │
└───────────────┬──────────────────────────────┘
                │ spawn + IPC (progress events, control)
┌───────────────▼──────────────────────────────┐
│ Supervised compute worker (one per active Run)│
│  • builds/uses RunRequest + Runner unchanged  │
│  • Reporter bridge → structured events        │
│  • artefact writes via gallop.io/report       │
│  • terminates cleanly on cancel/failure       │
└───────────────┬──────────────────────────────┘
                ▼
     gallop.api.Runner · gallop.api.multigpu.MultiGpuBackend
     gallop.config · gallop.core · gallop.optim · gallop.io · gallop.report
     (no UI, HTTP, or Pydantic-free-core violations introduced)
```

- **No duplicated run loop:** the worker calls `Runner(request, reporter=bridge).run()` (or an equivalent thin invocation). The server does not reimplement optimisation, swarm updates, learning-rate search, CIF writing, or backend selection.
- **No `pkill`/shell hacks:** cancellation is handled by the supervisor through process control/cooperative stop signalling and clean shutdown; the worker process owns GPU context and releases it on exit. The server records a terminal state and preserves artifacts.
- **One active GPU compute process by default:** queue serialises runs to avoid device contention/OOM. A per-run worker (spawn) isolates GPU memory, avoids reloading core state in the web process, and keeps the event loop responsive. Process-pool reuse is an optional optimisation, not an MVP requirement.
- **Result handling:** the worker reduces heavy `RunResult` data into typed progress/summary events plus persisted artifacts/series. Full arrays stay server-side or in files; the browser fetches downsampled plot series/data and full data only for export.
- **`Reporter` bridge:** implements `progress`, `warn`, `local_progress`, `learning_rate`; converts `ProgressUpdate`/`LearningRateSearch`/warnings into typed events; writes CIFs/manifest/archive using existing IO/report functions; handles `RunRequest.save_cif=false` and explicit result CIF writes as the lane does.
- **Validation without duplication:** server validates drafts with Pydantic models and optional parse-only structure build (data/ZM/CIF parsing, restraint resolution) without running optimisation. Browser displays issues; it does not own scientific validation.
- **Capability probing:** server reports devices, versions, backend resolution predicates result for current host, compile availability; used by Hardware/Review preview. No capability decisions in browser.
- **Auth/security:** default bind `127.0.0.1`; if binding non-loopback, require an explicit flag and generate/require a token (or clear warning); do not execute arbitrary shell commands from requests; upload paths sanitised; `.gpx` warning persists.
- **Static assets:** built web app served by the same server from package data (single origin, no CORS complexity); dev mode uses Vite dev server proxy.

### 7.3 Conceptual API and event contract

Versioned under `/api/v1`; all request/response bodies typed with Pydantic; OpenAPI generated; TypeScript types generated from OpenAPI; events typed and versioned.

| Resource / action | Purpose | Contract highlights |
|---|---|---|
| `GET /api/v1/system` | Capabilities and host diagnostics | Devices (index/name/memory/availability), torch/Triton/compile availability, default resolved backend preview + reasons, workspace root, app/server mode, version, auth requirement |
| `GET /api/v1/meta/settings` | Schema-derived field metadata | Sections/fields, labels, descriptions, defaults, units, constraints, enums, advanced/expert level; avoids duplicated defaults/help in frontend |
| `GET /api/v1/examples` | Packaged examples | Id, name, description, programme, required/optional files, ZMs, DoF, expected role |
| `GET /api/v1/workspaces` / `POST` | List/create/switch workspaces | Workspace metadata and paths; rename/delete with safeguards |
| `GET /api/v1/workspaces/{id}` | Workspace overview | Current draft summary, recent runs, workspace path |
| `GET/PUT /api/v1/workspaces/{id}/draft` | Read/save draft | Draft schema (settings + launch options + file references), version/ETag for conflict detection; validation issues |
| `POST /api/v1/workspaces/{id}/files` | Upload files | Multipart, stream to workspace staging, return file id/name/size/sha256/role/detected kind; no overwrite |
| `DELETE /api/v1/workspaces/{id}/files/{file_id}` | Remove upload | Only affects future drafts; runs keep snapshots |
| `POST /api/v1/workspaces/{id}/validate` | Validate draft/request | Returns structure summary (cell, SG, reflections, DoF, fragments) + structured issues (`path`, `severity`, `code`, `message`, `action`) without running optimisation |
| `GET/POST/PUT/DELETE /api/v1/presets` | Preset library | Built-in read-only + user presets; schema version, description, settings + launch options |
| `GET/POST /api/v1/settings/import` | Import settings document | File or JSON; detects schema version/legacy; returns diff/groups and issues; apply selected groups |
| `POST /api/v1/workspaces/{id}/runs` | Launch or queue run | Body: validated run draft/spec + queue option; returns run id/status; snapshots inputs/settings; rejects blockers |
| `GET /api/v1/runs` | History listing | Filters (workspace/status/structure/programme/date), pagination, summary projections |
| `GET /api/v1/runs/{id}` | Run detail/snapshot | Status, phase, progress snapshot, metrics, warnings, artifact list, error (if any), provenance |
| `GET /api/v1/runs/{id}/events` | Live progress stream | SSE with typed events, event ids, `Last-Event-ID` reconnect; heartbeat; terminal event |
| `POST /api/v1/runs/{id}/cancel` | Cancel queued/active run | Idempotent; returns accepted status; terminal state via events/snapshot |
| `POST /api/v1/runs/{id}/rerun` | Rerun from snapshot | Creates new run id; optionally accepts overrides (duplicate and edit goes through draft) |
| `DELETE /api/v1/runs/{id}` | Delete run/artifacts | Confirmed in UI; removes run folder; history updated |
| `GET /api/v1/runs/{id}/artifacts/{artifact}` | Download artifact | Streams files with proper headers: best CIF, per-iteration CIF, archive ZIP, animation, settings, manifest, log |
| `GET /api/v1/runs/{id}/series/{name}` | Plot data | Downsampled/structured series for convergence/swarm/profile/learning rate; query for iteration/run; full data via artifact |
| `GET /api/v1/runs/{id}/structure?iteration=N` | Structure CIF for viewer | Returns CIF text/URL for selected iteration; if absent, explicit unavailable issue |
| `POST /api/v1/runs/compare` or client-side from IDs | Compare 2–4 runs | Settings diff, metrics, series refs, input compatibility warning |

**Event types (SSE):**

- `run.queued` — position, run id.
- `run.started` — phase "preparing", resolved device/backend preview, warnings.
- `phase.changed` — `preparing | learning_rate | running | finalising`.
- `learning_rate.progress` / `learning_rate.completed` — progress samples and final `LearningRateSearch` summary/curve ref.
- `run.progress` — run_index/total_runs, iteration/total_iterations, local_iteration/total_iterations (nullable for multi-GPU/unknown), best_chisqd, elapsed_seconds, throttled; event markers when scheduled actions occur.
- `iteration.completed` — lightweight summary (best/mean chisqd, profile, elapsed), artifact IDs, series refs; no heavy arrays.
- `warning` — structured message + code (fallback, H-torsion override, multi-GPU fallback, etc.) + persistent flag.
- `run.completed` — summary metrics, artifact list, final provenance, elapsed.
- `run.failed` — structured error code/phase/message, recovery hints, preserved artifacts, log tail ref.
- `run.cancelled` — phase where cancelled, completed iterations/artifacts.
- `heartbeat` — keep-alive, connection liveness.

**Reconnect/snapshot semantics:** `GET /runs/{id}` returns the current snapshot equivalent to replaying events; SSE resumes via `Last-Event-ID` or a fresh snapshot. The browser can always fall back to polling the snapshot if SSE drops. Event payloads are small; series/artifacts fetched on demand, keeping UI responsive for large particle counts/profiles.

### 7.4 Stack options and trade-offs

#### Frontend

| Option | Runtime/install footprint | Fit for live state, charts, 3D, complex forms | Maintainability & ecosystem | Packaging/offline | Testing | Verdict |
|---|---|---|---|---|---|---|
| **React + Vite + TypeScript (SPA)** | Prebuilt static assets; Python side unaffected; initial bundle ~150–300 KB gz (3D viewer loaded separately) | Excellent: mature state/data libraries, charting, 3Dmol.js integration, accessible component patterns | Largest talent pool, stable ecosystem, strong typing/tooling; more boilerplate than Svelte | Static build shipped in wheel; no SSR/Node runtime; offline by vendoring assets | Vitest + Testing Library + Playwright; mature ecosystem | **Recommended** |
| **SvelteKit/Svelte + Vite** | Slightly smaller runtime/bundle (~40–80 KB less) | Very good; excellent reactivity and concise components | Less ecosystem/hiring, Svelte 5 migration risk; SSR features unnecessary for local app | Static adapter build; offline possible; similar packaging | Vitest + Playwright; decent | Strong runner-up; choose if maintainer strongly prefers Svelte |
| **HTMX + server-rendered templates** | Very light, no Node build, pure Python runtime | Weak for live streaming multi-panel charts, 3D viewer state, optimistic UI, client-side comparison; frequent server roundtrips | Simple server templates but complex partials and per-view state grow; testing still needs browser | Easy offline; minimal assets | Server tests + Playwright; simpler DOM | Not recommended for this rich dashboard; viable only for a much simpler monitor-only app |
| **Plain Web Components / Lit + small store** | Tiny runtime, no framework lock-in | Feasible but must hand-roll routing, data fetching, forms, accessibility patterns, charts integration | Lower dependency count, higher bespoke code/maintenance risk | Easy static bundle | Web Test Runner/Playwright; fewer helpers | Not recommended: maintenance cost outweighs weight savings |
| **Next.js / Remix SSR** | Node/runtime complexity; SSR not needed for single-user local app | Overkill; streaming SSR/server actions add packaging problems | Framework churn/server runtime | Requires Node runtime or static export; offline complexity | Complex | Rejected |
| **Streamlit (current)** | Heavy optional stack (Streamlit, pandas, Altair, matplotlib, mpld3, py3dmol); version pinning | Poor fit for background jobs, multi-screen state, live control, custom layout | Rerun-state hacks; UI tests coupled to AppTest/widgets | Works offline-ish but heavy; server-side scripting | AppTest only; brittle markup | Rejected |

#### Backend

| Option | Fit with typed contracts/Pydantic | Streaming/async | Weight & maintenance | Verdict |
|---|---|---|---|---|
| **FastAPI** | Native Pydantic v2 (already a core dependency), OpenAPI, result models → TS types | Async routes, StreamingResponse SSE, background supervision patterns | Adds FastAPI + Uvicorn + small deps; very well maintained | **Recommended** |
| **Starlette** | Manual integration with Pydantic/OpenAPI | Async/SSE good | Lighter than FastAPI but re-implements schema/validation/OpenAPI glue | Reasonable if minimal deps is paramount; not worth reinventing |
| **Flask** | Separate Pydantic integration, manual OpenAPI | Sync-first; SSE via streaming/threads possible but more friction; blocking GPU work must be offloaded | Familiar and light | Not recommended: weaker typed/async/streaming story |
| **REST only via existing Python CLI?** | N/A | No streaming/job state | Too coupled/awkward for browser | Rejected |

#### Packaging and desktop shell

| Option | Trade-offs | Verdict |
|---|---|---|
| **Browser SPA + local FastAPI server** | Normal launcher opens default browser; remote/SSH/Colab compatible; no native shell; smallest footprint; proper web security model on loopback | **Recommended** |
| **Desktop wrapper (pywebview / Chrome app mode)** | Nice icon/window feel; pywebview adds platform webview dependencies; app-mode browsers availability varies | Optional later convenience (`--app`), not required |
| **Electron** | Heavy download/runtime, duplicate packaging across OSes, security updates; no benefit over browser | Rejected |
| **Tauri** | Small bundles, but requires Rust toolchain/build per platform and Python sidecar/packaging complexity; overkill for current install workflow | Rejected/optional far future |

### 7.5 Recommendation and rationale

**Recommendation:** **FastAPI + Uvicorn optional extra serving a prebuilt Vite + React + TypeScript SPA**, with:

- Pydantic v2 API/event contracts and generated TypeScript types.
- SSE for progress (with snapshot fallback); normal HTTP downloads.
- A supervised child process per active run invoking the existing `Runner` with a `Reporter` bridge; no duplicated computation.
- Workspace filesystem store with manifests; no CWD writes.
- Vendored 3Dmol.js, uPlot (or lightweight SVG charts), and system/bundled fonts; no CDN.
- Node used only for frontend development/CI build; the built static bundle is packaged into the wheel/sdist.

**Why this wins against the brief:**

1. **Lightweight install/runtime:** the Python UI runtime is a few small packages rather than the current Streamlit/pandas/Altair/matplotlib/mpld3 stack; charts render in the browser; no Node at runtime; prebuilt assets keep start-up fast.
2. **Maintainability:** React/TypeScript is the largest ecosystem for accessible complex UI, data fetching, and chart/3D integration; FastAPI aligns with Pydantic already in `gallop.config`, eliminating a second validation vocabulary.
3. **Packaging on Windows/Linux/Anaconda:** pure Python server + static assets works everywhere Python does; spawn-based worker aligns with existing Windows multi-GPU needs; no native Node or Electron dependency.
4. **Remote/offline:** same server works on localhost, SSH tunnels, Colab/Kaggle tunnels; vendored assets mean no internet needed in the lab.
5. **Testing:** Playwright, Vitest, pytest contract tests all have mature tooling; no reliance on Streamlit internals.
6. **Reuse, not rewrite:** `Runner`, `RunRequest`, `RunResult`, `RunSummary`, `MultiGpuBackend`, `gallop.io`, `gallop.report` stay authoritative; the redesign is an adapter/service shell plus frontend.

**Key trade-off accepted:** building a React UI requires a frontend build pipeline and frontend skills; mitigated by shipping prebuilt static assets, keeping Python-only contributors able to work on the server/core without Node, and enforcing a typed contract + design system so the frontend surface is predictable. Svelte remains a credible alternative if the maintainer prioritises smaller bundle/simpler components; the API and operating model are frontend-agnostic.

### 7.6 Packaging, offline, remote and desktop specifics

- **Extras:** core install unchanged; `ui` extra adds the server runtime only (e.g. `fastapi`, `uvicorn`); frontend assets are package data; optional standalone animation export dependency (`py3dmol`) can remain under a smaller optional extra or be replaced by a self-contained HTML generator using the vendored viewer (decide in Phase 1/2). Streamlit, pandas, Altair, matplotlib, and mpld3 leave the runtime UI stack on retirement.
- **Wheel/sdist:** CI builds the frontend, bundles assets into package data, verifies offline loading (network blocked) and an asset manifest/hash; tests the wheel in a clean venv. Keep source/build scripts in repo; no Node needed for users.
- **Launcher:** `gallop-ui` starts Uvicorn on `127.0.0.1` with a chosen free port by default, opens the browser unless `--no-browser`, prints URL; options for `--host`, `--port`, `--workspace-root`, optional `--token`/auth for non-loopback; clear error if port unavailable; graceful shutdown stops active worker cleanly or marks interrupted.
- **Notebook/cloud:** document running the server on Colab/Kaggle plus ngrok/tunnel; the app is still browser-based, no Streamlit-specific notebook integration required.
- **Windows/Linux:** test launcher paths, paths with spaces/Unicode, spawn multiprocessing, firewall prompts for localhost, file locks; `installer.bat`/`run-gallop.bat` continue to work (update if needed to pass new flags).
- **Offline:** vendor all JS/CSS/viewer assets; no external fonts/CDN/analytics; optional help links to online docs only as hyperlinks.
- **Desktop shell:** optional future `--app` using installed browser app-mode or pywebview; no Electron dependency.

### 7.7 Explicitly rejected implementation patterns

- Reimplementing the GALLOP run/learning-rate/swarm/backend logic in the server or browser.
- Running compute directly inside the request handler/event loop.
- Shelling out to `pkill`/process-name matching, `streamlit run` subprocess wrapping, or CWD scratch conventions.
- Storing UI state in an opaque global or per-widget rerun mechanism; no `st.*` equivalents.
- Parsing CIF/Z-matrix/restraint logic in the browser; no authoritative validation duplicated client-side.
- Shipping CDN-dependent viewer/plot libraries or requiring internet for lab use.
- A desktop Electron app or a hosted cloud service as a prerequisite for the redesign.

---

## 8. Maintainability, extensibility and testing strategy

### 8.1 Component boundaries

| Layer | Owns | Must not own | Contract/test seam |
|---|---|---|---|
| `gallop.core/optim/io/report` | Numerical core, run primitives, IO, CIF/animation writers, Z-matrix/data parsing | HTTP, UI state, Streamlit | Existing core tests, import-linter boundary |
| `gallop.config` | Validated `RunSettings`, `Restraint` union, `RunRequest`, `RunSummary`; settings document load/save | UI widget state, filesystem workspace logic | Schema/default tests; API validation; generated metadata |
| `gallop.api` | `Runner`, `Reporter` protocol, events data (`ProgressUpdate`, `LearningRateSearch`), `MultiGpuBackend`, `RunResult`, out-of-memory classification | Browser/HTTP, job queue filesystem | Runner tests, reporter contract tests, multi-GPU tests |
| `gallop.io` / `gallop.report` | External data parsing/writing, result CIFs, archive contents source, animation/trajectory frames | HTTP/workspace policy | IO boundary tests |
| `gallop.app.web` (new server package) | HTTP routes, validation service, workspace store, presets/settings library, job supervisor, SSE broker, static asset hosting, reporter bridge, provenance/manifests | Optimisation math, duplicated run loop, UI rendering | FastAPI contract tests, supervisor tests with fake Runner, workspace tests |
| Frontend (`web/`, built to static assets) | Screens, components, design system, charts, 3D viewer, client state/routing, accessibility | Scientific validation or compute | Vitest component/unit tests, Playwright E2E, axe, visual regression |
| `gallop.app.streamlit` (retired) | Old UI until parity gate | New features; no parallel evolution | Frozen, then removed with Streamlit deps/tests |

- Import-linter/build rules enforce: core/optim receive no UI/HTTP imports; server never imports Streamlit; browser assets contain no scientific computation; only `Runner` orchestrates runs.
- Keep package initialisers as interfaces/re-exports; implement server/service logic in named modules (consistent with repo conventions). No Pydantic in core/optim beyond existing boundaries.

### 8.2 Typed contracts and settings evolution

- **Single source of truth:** every API request/response is a Pydantic model; OpenAPI is generated automatically and TypeScript types are generated from it in CI; mismatches fail the build. Event schemas (union with discriminator) are shared/tested.
- **Settings metadata endpoint:** Pydantic field descriptions/labels/defaults/constraints feed the UI's settings reference, tooltips, defaults, and validation hints. Add descriptions to settings fields where missing; CI can enforce coverage as part of readiness.
- **Draft/launch split:** Draft contains `RunSettings` + launch options (programme, file refs, profile/step, MDB, name, animation, memory warm-up) and maps to `RunRequest` + small launch wrapper. Do not carry Streamlit widget state.
- **Retire `UIState` (proposed):** move structure name → `RunRequest.name`, animation → `RunRequest.save_trajectories`, restraints → `RunSettings.optimiser.restraints`, memory warm-up → launch option, temperature → `RunSettings.structure.temperature`, profile/step → `RunRequest.profile/step`. This removes the duplicate string-restraint representation and makes run requests self-contained. Whether `UIState` is deleted from `gallop.config` or retained only as a legacy-document type is a maintainer decision (§9.4).
- **Settings document versioning:** write a versioned document (e.g. `{"schema_version": N, "run_settings": ..., "launch_options": ...}`); import supports explicit migration for the legacy `run_settings` + `ui_state` shape with a preview/diff; do not silently reinterpret untyped fields. Clean-break rule applies to internal code; user-facing import should fail clearly or migrate explicitly.
- **Result/event contracts:** stream `RunSummary`-like scalars, structured issues, event markers, artifact descriptors, and downsampled series; never send full trajectories/gradients over SSE. Archive/provenance schema is versioned and documented.

### 8.3 Design system governance

- A small component library with tokens (colour, type, spacing, radius, shadow, motion) and components specified in §6.9; no one-off CSS in screens beyond layout composition.
- A living **Design System / Kitchen Sink** page (dev-only or internal route) renders every component in light/dark and all states (default/hover/focus/disabled/error/loading) for review and visual tests.
- Charts and 3D viewer are wrapped as shared components with consistent chrome, accessibility fallbacks, and export controls.
- Figma/design source optional; repository tokens are authoritative. Changes to tokens/components require a visual review (screenshots) and accessibility check.
- Keep the visual language restrained: any new component must reuse existing tokens or propose a token change, not invent local values.

### 8.4 Testing strategy

| Test layer | Scope | Tooling / approach | Gate |
|---|---|---|---|
| **Python unit/service** | Workspace store, manifest/provenance, draft model mapping, validation service, preset/settings import, job supervisor state machine (with fake Runner), reporter bridge event conversion, error classification, filename/naming sanitisation, cancellation lifecycle | pytest; no GPU; no browser | CI required |
| **API contract** | Every endpoint: schemas, status codes, structured validation issues, SSE event sequences, reconnect/snapshot equivalence, download headers, path traversal/upload safety, non-loopback auth/token, static asset/offline | FastAPI TestClient + schema/snapshot tests; OpenAPI diff gate; generated TS types check | CI required |
| **Runner integration** | Tiny packaged CPU example through real server + `Runner`: complete run, learning-rate on/off, constraints, restraint submission, profile-disabled reasons; no GPU | pytest with CPU, temp workspace; fast (tiny particles/iters) | CI required |
| **Frontend unit/component** | Form validation/display logic, dirty/default/diff calculations, chart reducers/downsampling, state stores/routing, restraint editor, keyboard interactions | Vitest + React Testing Library; jsdom where possible | CI required |
| **End-to-end browser** | Start → example → review → launch → live progress → results → download; upload flows per programme (parse mocks/real fixtures); restraint editor; refresh/reconnect; cancel; queue; history; compare; settings/preset import/export; OOM/failure injection; legacy archive reader | Playwright headless, real server, temp workspace; CPU tiny run; deterministic seeded config; network disabled; screenshots at key steps | CI required for critical paths; optional GPU-marked E2E |
| **Accessibility** | Automated axe checks on primary routes in light/dark; keyboard walkthroughs; focus order/traps; screen-reader spot checks; contrast token checks | axe-core/Playwright; manual checklist per release | Required before parity gate |
| **Visual regression** | Key screens in light/dark, empty/loading/error/running/complete states; component gallery | Playwright screenshots with deterministic data; tolerances; review diffs | CI advisory/required for UI PRs |
| **Performance budgets** | JS bundle size; first meaningful paint/start-up; SSE event latency; UI responsiveness while streaming; API latency; large run hover/plot performance | Bundle analyzer in CI; startup timing; Playwright/trace; server benchmarks | Budget gate/budgets tracked |
| **Packaging/offline** | Wheel/sdist includes built assets, example data, `Default.json`, `py.typed`; install in clean environment; launch with network blocked; CPU-only start; import gallop without UI; Windows/Linux paths | CI matrix; smoke tests | CI required |
| **GPU / multi-GPU / optional** | Real multi-GPU split, fallback, fused/compile selection, animation/profile on GPU; may be manual or self-hosted runner | pytest `gpu`/`ui-slow` markers; optional Playwright GPU path | Optional/nightly, not a PR blocker |
| **Migration parity** | During migration only: run identical validation/settings/outputs through old and new stacks for representative cases; verify current controls all mapped | Temporary dual-run script/tests, removed with old UI | Required for parity gate, then deleted |

- **No Streamlit AppTest in the new stack.** Tests assert typed values, HTTP/JSON/event contracts, DOM accessible roles/text, files/artifacts, and browser behaviour—not Streamlit widget internals.
- **Test determinism:** tiny CPU example configuration for E2E (small particles/iterations, `find_lr` off or quick) with explicit seed; temp workspace per test; no shared CWD; no network.
- **CI shape:** (1) existing core tests unchanged; (2) server/API tests; (3) frontend lint/type/unit/build; (4) Playwright E2E with built assets and CPU tiny run; (5) packaging/offline smoke; (6) optional GPU jobs. Keep core CI headless and UI-free; UI tests use `ui` marker.
- **Test data:** repo-owned example files and tiny synthetic CIF/ZM fixtures; never commit external dataset outputs; OOM/error states via controlled fake/mocked crashes or injected errors, not real GPU OOM in CI.

### 8.5 Retiring the Streamlit app: clean break vs parallel

| Approach | Pros | Cons | Recommendation |
|---|---|---|---|
| **Clean break after parity gate** — new UI becomes `gallop-ui`; Streamlit code/deps/tests removed in one release | One UI to maintain/test/docs; no divergence; lighter installs; clean architecture | No fallback if a hidden feature is missed; users must upgrade once | **Recommended**. De-risk with a hard parity gate plus a preview/beta period before the switch |
| **Parallel opt-in** — ship `gallop-ui` (new) and `gallop-ui-legacy`/`--legacy` for one release | Fallback if something breaks; gradual user migration | Double maintenance/tests/docs; shared config drift; users see an unstable split; contradicts clean-break direction | Only as a one-release emergency option; avoid if parity gate is thorough |
| **Keep Streamlit indefinitely behind a URL** | Maximum compatibility | Blocks dependency removal and long-term maintenance savings; two UI contracts | Rejected |

**Migration sequence:**
1. Develop the new app on a branch/lane; keep it unreleased or announced as a preview entry point; existing `gallop-ui` remains until the switch.
2. Run the **parity gate** (§9.2) in a clean environment against a matrix of inputs, settings, and failure modes; ensure README/docs data prep instructions still match.
3. Switch `gallop-ui` to the new launcher; update installer scripts, README, CHANGELOG, and tests; tag a release.
4. Remove `gallop.app.streamlit`, Streamlit/legacy UI tests, and runtime dependencies (Streamlit, pandas/Altair/mpld3/matplotlib unless retained for a justified export path); verify package data and headless imports; keep a short migration note for saved settings and legacy `GALLOP_results` archives.
5. Update contributor docs and CI; remove temporary migration-parity tests that refer to the old UI.

### 8.6 Documentation and contributor onboarding

- **User docs:** README quickstart for new UI; local/remote/SSH/Colab launch instructions; data-preparation checklists (preserving README detail); guide to presets/settings/restraints/results; migration notes for saved settings and old archives; troubleshooting (OOM, fallback, workspaces).
- **In-app docs:** embed/summarise the same content so the app doesn't depend on README availability; settings reference generated from schema; diagnostics page copyable for issue reports.
- **Developer docs:** architecture overview and boundaries; API/event contract reference (OpenAPI + schema docs); "add a setting" recipe (config field/description → server metadata → frontend section/preset → tests/docs); "add a results view" recipe; design system guide; workspace/run manifest schema; job supervisor/cancellation behaviour; packaging/static asset build instructions; test/CI map.
- **Onboarding for contributors:** one command for dev setup (server + Vite dev), one command for building assets, headless no-GPU test suite, pointer to example fixtures; no secrets/credentials.

### 8.7 Extensibility recipes (future changes)

- **New input format/parser:** add parser in `gallop.io` registry and `RunSettings`/request metadata if needed; add file role + validation in server, programme card/upload hints and test fixtures in UI; no run-loop changes.
- **New optimiser/PSO setting:** add field + description/constraints to the owning `RunSettings` section; metadata endpoint and generated reference pick it up; place in Standard/Advanced/Expert group and preset diff automatically includes it; add validation/API tests and UI placement tests.
- **New result plot/view:** compute/serve series via API from `RunResult`/artifacts; add reusable chart card + Results tab; accessibility table fallback; E2E snapshot.
- **New preset:** versioned data in package or user library; no code path special-casing.
- **New export/artifact:** writer belongs in `gallop.io`/`report`; server registers artifact descriptor and download route; manifest includes it; UI adds download row.
- Avoid speculative plugin systems; clear typed seams are enough.

---

## 9. Roadmap, acceptance criteria and decisions

### 9.1 Phased delivery

Estimates are indicative for one experienced full-stack developer; sequence may overlap where file ownership is disjoint. No phase ships Streamlit removal before the parity gate.

| Phase | Goal and user value | Key deliverables | Exit acceptance |
|---|---|---|---|
| **Phase 0 — Decisions & contract design** (1–2 wks) | Remove ambiguity; protect scientific parity; no user-facing value yet | Approved stack; API/event contract; draft/RunRequest mapping incl. `UIState` retirement; settings-document/legacy import decision; workspace layout/manifest; design tokens + wireframes validation; persona/UX copy review; test plan; update parity matrix with maintainer sign-off | Maintainer approves stack, API, migration/legacy policy, preset policy; designs reviewed; contract spike proves a tiny example through FastAPI + static SPA shell |
| **Phase 1 — Foundations and thin slice** (2–3 wks) | First end-to-end proof: run packaged example from browser, watch live progress, download CIF | Server skeleton + typed metadata/validation/system endpoints; workspace store; upload/example ingestion; draft persistence; supervised worker + Reporter bridge + SSE/snapshot; launcher; static asset packaging; initial design system and screens (Start, Setup Data, monitor, minimal Results/download); CPU/GPU capability reporting | Packaged example runs end-to-end from built wheel in clean env (CPU); progress streams; refresh reattaches; cancel stops worker and preserves completed iterations; no CWD writes; API contract + E2E smoke pass; startup/bundle budgets measured |
| **Phase 2 — Core parity MVP** (3–4 wks) | A complete replacement for routine solves by Priya/Sam | Full Setup steps (Data/Structure/Settings/Review); all four programmes + file roles + examples; structure validation summary; structured restraint editor; Run/LO/PSO standard settings; learning-rate phase + plot; live monitor with event markers/ETA; Results tabs (structure, convergence, swarm, profile, iterations, files); local downloads; settings/preset load/save; OOM/error recovery; refresh/state restore; basic accessibility | Every "standard" parity row passes; all four programmes load/validate; tiny CPU runs produce CIF/zip equivalent to current; OOM/unknown/LR failures handled without reset; Playwright happy paths pass; inline validation catches blocking rules; workspace writes only |
| **Phase 3 — Full parity completion** (2–3 wks) | Experts and daily users no longer need Streamlit for any capability | Advanced/expert settings (backend/compile, PSO flags, torsion shadowing, PO, DW, etc.); multi-GPU split/device UI; queue + history + compare; animation playback/export; archive/Library incl. legacy `GALLOP_results` reader; presets/settings import-export with diff and legacy document handling; dark theme; keyboard shortcuts; accessibility fixes; in-app Help & Docs; diagnostics; warnings/fallback provenance | **Parity gate (§9.2) passes**; all Appendix A rows verified; multi-GPU path correct (where GPU available); accessibility audit passed; visual regression suite green; offline/packaged launch on Windows + Linux verified |
| **Phase 4 — Hardening, docs, retirement** (1–2 wks) | Lighter, cleaner product; maintainers freed from Streamlit | Remove Streamlit app/tests/deps; switch `gallop-ui` to new launcher; update README/CHANGELOG/installer scripts; final packaging/offline tests; user migration notes; performance/bundle tuning; clean up temporary parity tests/tools; final review/audit | Streamlit code/deps/tests removed; core headless suite unchanged/green; UI tests green on CPU; wheel/sdist verified; docs updated; worktree/release done |

**MVP definition:** Phase 2 delivers the first genuinely useful product for routine solves (single device, all programmes, standard settings, restraints, live monitor, results, downloads, recovery). Multi-GPU, queue/compare, expert flags, animations/archives/help and retirement complete in Phases 3–4.

### 9.2 Parity gate checklist (before retiring Streamlit)

A maintainer/independent reviewer must verify each item on a clean built package (CPU and, where available, GPU):

**Capabilities and controls**
- [ ] Every row in Appendix A is present at parity or deliberately dropped with documented rationale.
- [ ] All four input programmes (DASH, GSAS-II, TOPAS, SHELX) and their file-role requirements work, including profile χ²/step for DASH and SHELX `.hkl` + `.cif`/`.ins` handling.
- [ ] Packaged examples (Famotidine form B, Verapamil hydrochloride) and arbitrary uploaded datasets load, validate, and run.
- [ ] All `RunSettings` fields are reachable in Standard/Advanced/Expert UI (or documented read-only diagnostics for env overrides), with defaults matching `Default.json`.
- [ ] Restraints: distance/angle/torsion structured authoring, typed `Restraint` submission, weight types, validation, and round-trip in settings; legacy string formats migrated or clearly rejected with guidance.
- [ ] Learning-rate search on/off, auto/manual multiplication, schedule/cooldown, and reported values match current behaviour.
- [ ] PSO standard + expert flags and backend/geometry/intensities/compile settings behave equivalently; explicit incapable requests fail clearly; automatic fallback warnings and metadata are preserved.
- [ ] Multi-GPU device selection/percentages work, validation blocks invalid splits, fallback is explicit, and aggregate progress is clear.
- [ ] Torsion shadowing, randomise-worst, global update, PO, DW, reflection %/cutoff, memory warm-up, ignore-H/temperature/name, save trajectories all function and appear in provenance.

**Runs, output and parity**
- [ ] Same inputs/settings/seed yield equivalent CIFs, χ², profile statistics, and artifacts (within existing numerical contract; compared against Runner and, where deterministic, old app outputs during migration).
- [ ] Run lifecycle states, live progress, local progress, phase changes, event markers, ETA, cancellation, queue, history, restart/duplicate, and reconnect all work without CWD writes.
- [ ] Results surface: structure viewer (H toggle, cell/assembly, animation if saved), convergence, swarms, profile (DASH only with clear non-DASH state), iteration table, learning-rate sweep, downloads (best CIF, per-iteration CIFs, archive, animation, settings, manifest/log).
- [ ] OOM, unknown error, learning-rate failure, worker crash, backend fallback, and cancellation preserve inputs/completed results and provide actionable messages; no "Reset GALLOP" required.
- [ ] Archive/ZIP contents and download filenames are complete, collision-free, self-describing, and generated server-side; legacy `GALLOP_results` archives remain viewable/downloadable via the legacy reader.
- [ ] Workspace uploads/run snapshots avoid overwrites and preserve provenance hashes; deleting drafts does not mutate past runs.

**Product/engineering quality**
- [ ] Start/setup time-to-first-run targets met or documented deviations approved; startup, event latency, and bundle-size budgets met.
- [ ] Refresh/tab close/reconnect restores draft and run views; destructive actions confirm; no data loss in tested flows.
- [ ] Keyboard-only path through top tasks; axe checks clean on primary routes; contrast/focus/reduced-motion verified; charts have table alternatives.
- [ ] Offline build serves all assets without network; Windows and Linux clean installs launch and run the example; CPU-only start works; `import gallop` remains UI-free.
- [ ] API contract/OpenAPI/TS generation, server tests, frontend tests, Playwright E2E, packaging smoke and visual/a11y checks pass in CI.
- [ ] README/data-preparation docs reflect new UI; in-app Help works offline; diagnostics provide versions/devices/paths/logs.

### 9.3 Risks and mitigations

| Risk | Likelihood / impact | Mitigation |
|---|---|---|
| Hidden parity gap (feature or edge case lost) | Medium / High | Exhaustive Appendix A mapping; parity gate checklist; run old/new comparison during migration; pilot users on real datasets; keep Streamlit untouched until gate |
| Child-process/GPU supervision complexity (OOM, zombie workers, CUDA context cleanup, Windows spawn) | Medium / High | Spawn per run; explicit state machine; timeouts/heartbeats; cleanup in `finally`; tests with fake workers and real CPU runs; optional GPU nightly; never `pkill`; document interrupted state |
| CUDA non-determinism / scientific drift concerns | Low–Medium / High | UI never computes science; same Runner/settings; provenance records seed/backend; compare outputs via existing tolerances; no default changes |
| Large result payloads/streams make UI sluggish | Medium / Medium | Throttle local progress; stream summaries/event markers; downsampled series; fetch full data on demand; artifact downloads; performance budgets |
| Browser/offline packaging complexity (static assets, fonts, 3D viewer) | Medium / Medium | Commit to offline test; bundle all assets; CI builds static bundle; asset manifest/hash; wheel smoke test in clean env with network blocked |
| Frontend maintenance burden / contributor skills | Medium / Medium | Confine complexity to typed contracts/design system; generate TS types; prebuilt assets mean Python contributors don't need Node; choose React ecosystem for hiring/tooling; component gallery; docs; Svelte fallback explicitly considered |
| Scope creep into new scientific features | Medium / Medium | Non-goals enforced; no algorithm changes; open questions separate from MVP; parity matrix controls scope |
| Settings schema/legacy import errors | Medium / Medium | Versioned settings document; explicit legacy migration preview; tests for old/current/invalid docs; clear failure messages; presets versioned |
| Remote-mode security (open host/port, uploads) | Medium / High | Loopback default; warning + token for non-loopback; sanitised paths; `.gpx` warning; no arbitrary shell; docs on SSH tunnel |
| User adoption resistance to new layout | Medium / Medium | Presets/defaults preserve familiar workflow; keyboard shortcuts and search; in-app help; pilot with target personas; retain archive download compatibility; changelog/migration notes |
| Test flakiness (E2E charts/3D, timing) | Medium / Medium | Deterministic tiny fixtures/seed; API/snapshot tests for logic; avoid pixel-perfect assertions except visual suite; tolerant timing; headless core independent |
| Packaging static assets in wheel/sdist (Node build not available at install) | Medium / Medium | CI builds assets before packaging and includes them in both wheel/sdist; dev-only Node; hash check verifies assets match source |
| Old `GALLOP_results` / saved settings migration surprises | Low–Medium / Medium | Explicit legacy import/reader with preview; document where new workspaces live; no silent interpretation; decision recorded |

### 9.4 Open questions and decisions for the maintainer

| # | Decision | Options / recommendation |
|---|---|---|
| 1 | **Frontend stack** | Recommend React + Vite + TypeScript + FastAPI; Svelte is the main alternative. Decide before Phase 1. |
| 2 | **Migration style** | Recommend clean break after parity gate; max acceptable fallback is a single-release opt-in legacy entry point, not indefinite parallel UI. |
| 3 | **Release/version** | Ship new UI in a new release (likely 0.3.0 or 1.0 depending on release policy); decide whether to keep `0.2.x` Streamlit available on PyPI for one cycle. |
| 4 | **`UIState` retirement and legacy settings documents** | Recommend moving name/animation/restraints/memory-warm-up into request/launch options and typed `Restraint` list, retiring `UIState`; support explicit legacy-document import with preview (or one-time tool). Confirm whether legacy settings import is required or a clean rejection is acceptable. |
| 5 | **Built-in preset values and names** | Recommend only "Library default" as mathematically authoritative; any "Quick trial", "Production", "Memory-constrained" presets must be curated/approved by domain owner in Phase 0 with documented values. |
| 6 | **Exposing previously JSON-only settings** | Recommend exposing PSO representation flags and backend/compile controls under Expert mode with capability validation; confirm no objection (they remain default-safe). |
| 7 | **Workspace location / naming** | Recommend platform user-data `gallop/workspaces`, default workspace; confirm whether users need a folder picker on server/local mode and how workstations with existing `GALLOP_results` folders are handled. |
| 8 | **Archive and CIF naming** | Recommend readable slugs + run ids + manifest; confirm whether old ZIP naming must be preserved for downstream scripts or compatibility is not required. |
| 9 | **Standalone animation artifact** | Current app writes py3Dmol HTML files. Recommend browser playback + downloadable standalone HTML with vendored viewer; decide whether `py3dmol` stays in a small extra or is replaced entirely. |
| 10 | **Queue/concurrency policy** | Recommend one active compute run per server by default, queue for the rest; confirm whether concurrent CPU-only runs or GPU-assigned queues are needed in MVP. |
| 11 | **Remote access/auth** | Recommend loopback-only default; optional explicit host/port with token; confirm whether non-loopback token is sufficient or if OS-level user/SSH only is preferred. |
| 12 | **Legacy results browsing** | Recommend read-only legacy `GALLOP_results` reader in Library › Archives during transition; decide whether to keep it after one release. |
| 13 | **CI infrastructure for browser/visual tests** | Playwright headless in CI for CPU tiny runs; visual snapshots in CI or manual gate; GPU E2E optional/nightly. Confirm CI runner capacity/browser installation. |
| 14 | **Target browser/OS support matrix** | Recommend latest two versions of Chrome/Edge/Firefox/Safari; Windows 10/11, Linux (Ubuntu/Debian/Fedora); confirm Safari priority given macOS usage. |
| 15 | **Data retention** | Recommend manual deletion + user-configurable retention policy (no silent auto-deletion); confirm disk expectations for long runs/animations. |

---

## 10. Appendices

### Appendix A — Parity matrix: every current control/job/output and its new home

Legend: **Keep** = same behaviour in new home; **Improve** = capability retained with better UX/validation/placement; **Merge** = folded into another surface; **Drop** = deliberately removed as a user-facing concept.

#### A.1 App shell, navigation and launcher

| Current control / item | Current behaviour | Disposition | New home |
|---|---|---|---|
| `gallop-ui` launcher | Runs Streamlit via subprocess; opens browser | Improve | Same command starts local server + opens browser; adds `--host`, `--port`, `--no-browser`, workspace root, remote/auth options |
| `run-gallop.bat` / `installer.bat` | Launch/install helpers | Keep | Preserve command; update docs/args if needed |
| Sidebar "Choose function" radio: GALLOP | Main solve page | Improve | Global nav: Setup and Runs |
| Sidebar "Choose function" radio: View previous results | Sidebar/expander date browser for `GALLOP_results` ZIPs | Improve | Library › Archives + Runs › History; legacy ZIP reader for old `GALLOP_results` |
| Instructions page (commented out) / `help.md` | Unreachable; placeholder file | Improve (restore as real help) | Help & Docs screen; remove dead relative file read |
| Page title / title "GALLOP" | Streamlit web app, centered layout | Improve | Branded app shell, full-width responsive layout |
| Reset GALLOP button | Clears session state and reruns | Merge / drop | "Discard draft" / "Reset section to defaults" / "New run" with confirmations; no global reset required |
| Top-level "Solve" button | Validates/launches inline in same page | Improve | Setup › Review & Launch primary action ("Launch run", "Add to queue") |

#### A.2 Data and file setup

| Current control / job | Current behaviour | Disposition | New home |
|---|---|---|---|
| File source radio: Upload files / Use examples | Toggles uploader vs two examples | Improve | Setup › Data source selector + example cards |
| Example select: Famotidine form B | DASH `.sdi` + 1 ZM from package | Keep, improve | Example card with programme/DoF/description; Start and Setup |
| Example select: Verapamil hydrochloride | DASH `.sdi` + 2 ZMs from package | Keep, improve | Example card |
| Pawley programme radio: DASH | Loads `.sdi` source DASH | Keep, improve | Programme card + required/optional file checklist |
| Pawley programme radio: GSAS-II | Loads `.gpx` source GSAS + pickle warning | Keep, improve | Programme card + file role + persistent trust notice/acknowledgement |
| Pawley programme radio: TOPAS (experimental) | Loads `.out` source TOPAS | Keep, improve | Programme card marked Experimental |
| Pawley programme radio: SHELX (experimental) | Loads `.hkl` + `.cif`/`.ins` source SHELX | Keep, improve | Programme card marked Experimental; role validation for all three required inputs |
| DASH multi-upload accepting `.zmatrix .sdi .hcv .tic .dsl .pik .dbf .json` | Files written to CWD; classified by substring in filename | Improve | Role-aware workspace upload with extension rules, editable role, parse validation; no CWD writes |
| GSAS-II upload `.zmatrix .gpx .json .dbf` | `.gpx` written as bytes; pickle warning text | Improve | Same accepted types + role parsing + persistent warning |
| TOPAS upload `.zmatrix .out .json .dbf` | Writes text | Improve | Same accepted types |
| SHELX upload `.zmatrix .ins .hkl .cif .json .dbf` | Writes text; picks `.cif` over `.ins` | Keep, improve | Same accepted types; explicit validation that HKL + one of CIF/INS exists; role resolution clear |
| DASH "Optimise using profile χ²" checkbox | Appears only for DASH; sets request.profile | Keep, improve | Data step profile toggle with explanation; only DASH |
| DASH "Profile step size" input | Shown when profile on; min 1 | Keep, improve | Inline field under profile toggle, validation ≥1 |
| MDB `.dbf` upload role | Accepted as `.dbf`; passed to initial positions | Keep, improve | Optional MDB file role with explanation/tooltip |
| "Remove uploaded files once no longer needed" checkbox | Deletes uploaded temp files from CWD after build | Drop as user control | Workspace-owned staging/run snapshots + configurable retention; no user-facing CWD deletion |
| "Load GALLOP settings from json" checkbox | Uploaded `.json` treated as settings doc | Improve | Setup import action / Library import; grouped diff preview |
| Settings-field multiselect ("Choose settings to load") | Huge flat list of all `RunSettings`+UI fields; applied only when Solve clicked | Improve | Grouped-by-section diff/preview; apply before Review; immediately reflected in form |
| No-Z-matrices guard | Shows message, skips solve | Improve | Readiness blocker + file-role prompt; Launch disabled |
| Structure name auto-derivation | Derived from `.sdi`/`.gpx`/`.out`/`.cif`/`.ins` | Keep, improve | Structure identity auto-fills with editable name + slug preview; derived-from note |
| Structure name space replacement | Spaces replaced by `_` | Improve | Slug preview separate from display name; safe path naming |
| Z-matrix alphabetical sorting | Sorting before add | Keep | Deterministic ordering recorded in manifest |
| H-torsion conflict guard | Prints problem + silently turns H inclusion on and continues | Improve | Explicit blocking choice card; override recorded in provenance/settings |
| Uploaded files written to CWD | Overwrites/deletes same-named local files; UTF-8 decode failure | Drop | Workspace uploads + encoding-aware validation; no CWD writes |
| Uploaded settings JSON failure | Shows Streamlit error | Improve | Import error with field/path reason; current draft preserved |

#### A.3 Settings: general, structure, local optimiser, hardware

| Current control / setting | Current behaviour | Disposition | New home |
|---|---|---|---|
| Load settings: filename selectbox + Load | Reads packaged `Default.json` or user settings in platform dir; warning on unknown option; success/error | Improve | Library › Settings/Presets; load into draft with preview; DEFAULT always available |
| Save settings: name input + Save | Writes to platform user dir, appends `.json` | Improve | Save preset/settings, overwrite confirm, schema version, description; export JSON |
| `n_GALLOP_runs` ("Total number of GALLOP runs") | Number input ≥1 | Keep, improve | Setup › Settings › Run plan ("GALLOP runs per Run") |
| `n_GALLOP_iters` ("Total number of iterations per run") | Number input ≥1 | Keep, improve | Run plan |
| `seed` ("Set random seed … -1 randomise") | -1 or ≥0; note CUDA non-determinism; seeding now done by Runner | Keep, improve | Run plan; tooltip/provenance; no seeding during form render |
| `animate_structure` ("Save animation of trajectory…") | Checkbox + slowness note | Keep, improve | Run plan › Save trajectory animation (cost note); playback/download in Results |
| `structure_name` ("Crystal name (optional)") | Text input; spaces → underscores; blank derived | Improve | Structure identity (name + slug preview) |
| `temperature` ("Data collection temperature / K") | Number ≥0; >0 added to CIF | Keep, improve | Structure identity field with unit |
| Loaded/settings-derived defaults and reset-on-toggle | Some values reset inconsistently (e.g. legacy hard-coded defaults) | Improve | Defaults always from schema; dirty/reset state explicit; effective values shown |
| `optimiser.optim` | Adam/DiffGrad/Yogi select | Keep, improve | Local optimiser card |
| `n_LO_iters` | Number ≥1 | Keep, improve | Local optimiser card |
| `structure.ignore_H_atoms` ("Remove H atoms for speed") | Checkbox; overridden silently by H-torsion guard | Keep, improve | Structure identity; explicit conflict choice |
| Device selector ("Device to perform LO") | Auto/CPU/per-GPU/Multiple GPUs; labels via torch | Improve | Hardware card: device cards/select with detected GPUs, CPU fallback note |
| Multi-GPU GPU multiselect | Select GPUs when Multiple GPUs chosen; default all | Improve | Hardware card split rows (devices + percentages), select-all/equal split |
| Multi-GPU per-GPU percentage inputs | Number 0–100; error if sum ≠100 but run device not updated on error | Improve | Split rows with live total, validation blocking Launch until sum=100 and devices valid |
| Multi-GPU "no progress bars" note | Text note | Improve | Persistent mode note in Hardware/Review/monitor; aggregate progress shown |
| `include_PO` ("Include PO correction") | Checkbox | Keep | Calculation/Hardware group ("Preferred orientation correction") |
| `PO_axis` (Miller indices text) | Comma-separated 3 ints; invalid prints "Invalid PO axis!" but can retain stale value | Improve | Structured 3-index field with inline validation and focus; blocks Launch if invalid |
| `find_lr` ("Find learning rate") | Checkbox in Advanced | Keep, improve | Learning-rate mode toggle in Local optimiser; shown in Review |
| `find_lr_auto_mult` | Checkbox when find_lr on; auto factor displayed | Keep, improve | Learning-rate mode; result card shows applied mult |
| `mult` (multiplication factor) | Number when find_lr on and auto off; defaults inconsistent in old code (fixed in lane) | Keep, improve | Local optimiser field; conditional visibility |
| `lr` (manual learning rate) | Number when find_lr off; `%.4f` | Keep, improve | Local optimiser field; conditional visibility |
| Discovered learning rate/mult | Shown in plot expander; written back to settings object; settings JSON saved later | Improve | Learning-rate result card during run + Results; effective values in provenance/settings snapshot |
| `learning_rate_schedule` | 1cycle/sqrt/constant select | Keep, improve | Local optimiser + Advanced |
| `n_cooldown` ("Cooldown iters") | Number only for 1cycle; old min/max bug fixed in lane | Keep, improve | Advanced optimiser inline with schedule; constraints validated |
| `loss` ("Loss function to minimise") | sum/xlogx/sse select | Keep, improve | Advanced optimiser |
| `reflection_percentage` ("% of reflections to include") | Number 0.1–100 | Keep, improve | Calculation card with live selected count after data load |
| `percentage_cutoff` ("% correlation to ignore") | Number 0–100; passed to data loading | Keep, improve | Calculation/Data advanced with explanation |
| `include_dw_factors` ("Include DW factors in chisqd calcs") | Checkbox | Keep, improve | Calculation advanced |
| `memory_opt` ("Reduce local opt speed to improve GPU memory use") | Checkbox; warm-up single-particle gradient-free evaluation | Keep, improve | Hardware › Memory-friendly warm-up with honest explanation; linked from OOM recovery |
| `torsion_shadowing` ("Use torsion shadowing") | Checkbox | Keep, improve | Local optimiser Advanced |
| `Z_prime` ("Enter Z' of structure") | Number ≥1 when shadowing | Keep, improve | Conditional under torsion shadowing; tooltip |
| `shadow_iters` ("Number of shadowing iterations") | Number 0..n_GALLOP_iters | Keep, improve | Conditional under torsion shadowing; marker on timeline |
| Restraint enable checkboxes (distance/angle/torsion) | Three separate enable checkboxes | Merge | Restraint list: rows present and enabled = active; group toggle optional |
| Restraint count inputs (n_distance/angle/torsion) | Three number inputs controlling row count | Drop as separate control | "Add restraint" rows; rows are the source of truth |
| Distance restraint rows | Comma string `atom1,atom2,distance,weight` | Improve → typed | Structured restraint editor row (2 atoms, Å, weight) |
| Angle restraint rows | Comma string `atom1,atom2,atom3,atom4,angle,weight` (5-field rejected in lane) | Improve → typed | Structured restraint editor row (4 atoms, °, weight) |
| Torsion restraint rows | Comma string 4 atoms, angle, weight | Improve → typed | Structured restraint editor row (4 atoms, °, weight) |
| `restraint_weight_type` | min_chisqd/chisqd/constant select | Keep, improve | Restraints section header with explanation |
| `optimiser.restraints` typed list (JSON/env) | Applied by Runner at build; not editable in widgets | Improve (expose) | Same structured restraint editor; single representation for UI and settings |
| `pso_representation` (angles/sincos) | JSON/env only | Improve (expose) | Expert › PSO representation |
| `pso_quat_correct`, `pso_haar_init`, `pso_asu`, `pso_perm`, `pso_clamp_frac` | JSON/env only | Improve (expose) | Expert › PSO representation with descriptions/reset |
| `backend` (`auto`/reference/compile/fused), `geometry_backend`, `intensities_backend` | JSON/env only; Runner resolves/fallback | Improve (expose) | Expert › Backend & compilation with resolved preview, capability validation, fallback messages |
| `triton_block_s`, `allow_compile`, `compile_mode` | JSON/env only | Improve (expose) | Expert › Backend & compilation advanced controls |
| Environment `GALLOP_*` overrides | Read into RunSettings at server/worker start; not visible in UI | Keep, document | Diagnostics shows effective overrides; Review/Provenance indicates "from environment" |

#### A.4 Settings: particle swarm

| Current control / setting | Current behaviour | Disposition | New home |
|---|---|---|---|
| `pso.n_swarms` ("Number of swarms") | Number ≥1 | Keep, improve | Particle swarm card |
| `pso.swarm_size` ("Number of particles per swarm") | Number ≥1, step 100 | Keep, improve | Particle swarm card |
| Total particles display | Text "Total particles =" product | Keep, improve | Live total in card + Review + guidance for very large plans |
| `global_update` ("Periodic all-swarm global update") | Checkbox | Keep, improve | Advanced PSO |
| `global_update_freq` | Number 1..n_GALLOP_iters when enabled; else set to n_GALLOP_iters | Keep, improve | Conditional Advanced field; warning if > iterations |
| `randomise_worst` ("Periodically randomise worst performing particles") | Checkbox | Keep, improve | Advanced PSO |
| `randomise_percentage` | Number 0–100 when enabled | Keep, improve | Conditional Advanced field |
| `randomise_freq` | Number 1..n_GALLOP_iters when enabled; else n_iters+1 | Keep, improve | Conditional Advanced field; warning if > iterations |
| `c1` (social component) | Number ≥0 | Keep, improve | Advanced PSO |
| `c2` (cognitive component) | Number ≥0 | Keep, improve | Advanced PSO |
| `inertia_type` | ranked/random/constant select | Keep, improve | Advanced PSO |
| `inertia` | Number ≥0 when constant | Keep, improve | Conditional Advanced field |
| `inertia_bounds` | Lower/upper numbers when non-constant | Keep, improve | Conditional Advanced fields with ordering validation |
| `limit_velocity` | Checkbox | Keep, improve | Advanced PSO |
| `vmax` | Number ≥0 when limit enabled | Keep, improve | Conditional Advanced field |

#### A.5 Execution jobs and live monitoring

| Current job / behaviour | Current implementation | Disposition | New home |
|---|---|---|---|
| Build structure + add data + ZMs | `main` → `Crystal.add_data` + `add_zmatrix` | Keep, improve | Server validation/preparation using `RunRequest`/Runner; no duplicate logic |
| Apply UI restraints after Runner construction | `apply_ui_restraints(runner.structure, ui_state)`; error stops app | Improve | Restraints included in `RunSettings.optimiser.restraints` before launch; structured validation; no post-construction stop |
| Remove uploaded files | `remove_uploaded_files` deletes CWD files | Drop | Workspace-managed staging; snapshots immutable |
| Memory warm-up | `improve_GPU_memory_use` single-particle pass | Keep, improve | Pre-run phase visible in monitor/Diagnostics; option in Hardware; linked OOM guidance |
| Save settings JSON to CWD | `<name>_GALLOP_Settings.json` written at first iteration, zipped then deleted | Improve | Run snapshot `settings.json` + manifest written inside run folder at launch/prepare; downloadable |
| Learning-rate search | `find_learning_rate`; status text, local progress bar, plot, writes lr/mult | Keep, improve | Distinct lifecycle phase + streaming progress + result card + provenance |
| Outer loop over `n_GALLOP_runs` | Sequential runs, new swarm/initial positions after first | Keep | Runner untouched; monitor shows GALLOP run k of N |
| Per-iteration state text + scheduled hints | `get_itertext`: global update, shadow removal, randomise hints | Improve | Phase/iteration text + event timeline markers/log entries |
| Single-GPU/CPU local optimisation | `optim.local.minimise` with settings/device/lr/etc. | Keep | Runner worker unchanged |
| Multi-GPU local optimisation | `MultiGpuBackend` + spawn pool; no progress bars | Keep, improve | Same backend via Runner; aggregate progress + honest limitation + device split provenance |
| PSO update | `swarm.update_position(result)` | Keep | Runner |
| Randomise worst at frequency | Random uniform positions, reset best/velocity for percentile-selected particles | Keep | Runner; UI shows scheduled markers |
| Torsion shadowing disable at `shadow_iters` | Toggle off + add ±0.157 rad noise to internal | Keep | Runner; UI shows marker |
| Local progress bar + χ² min display | Streamlit progress + every 10th step text; single device only | Improve | Streamlit-free UI monitor; throttled streaming events; multi-GPU aggregate/limitation note |
| Run start text ("Run n of m") | Placeholder text | Improve | Monitor header + progress model |
| Learning-rate/local progress errors | Caught RuntimeError → memory vs unknown; no propagation | Improve | Structured `run.failed` error with phase + recovery actions; inputs/completed iterations preserved |
| Optimisation RuntimeError (OOM/unknown) | Display error and break; advice "Reset GALLOP" | Improve | Guided OOM/error panel; duplicate-with-changes; logs; no reset |
| Runner fallback / H-torsion / multi-GPU warnings | Streamlit warnings | Improve | Persistent banners + provenance/log; explicit acknowledgements where setup-time |
| No explicit completion event | Last iteration stays rendered; no done state | Improve | Terminal `run.completed` state, toast, Results summary, notification/tab title |

#### A.6 Plots, viewer and results analysis

| Current output / view | Current behaviour | Disposition | New home |
|---|---|---|---|
| Iteration table (best χ², time/min, reversed) | Per-iteration table during run | Improve | Results › Iterations table + Convergence chart; live best χ²; CSV export |
| Swarm plot | Altair interactive tick plot grouped by subswarm | Improve | Results › Swarms interactive chart with best highlight, iteration/run selector, table fallback, export |
| Structure viewer ("View structure") | py3Dmol 600×400; full-cell assembly, unit cell, spheres/sticks; H always hidden; temp CIF | Improve | Results › Structure viewer responsive with toolbar (cell, H toggle, style, reset, export, fullscreen); default hides H; provenance CIF |
| Structure animation | Optional `plot_iter_<n>_both_anim.html`; slow warning; shows last frame during run | Keep, improve | Results › Structure animation playback (play/pause/frame), downloadable standalone HTML, cost warning; optional output toggle |
| Profile stats (`χ²_int`, `χ²_prof`, ratio to Pawley, with-H note) | Text under Profile tab for DASH | Keep, improve | Results › Profile metric tiles and provenance; definitions available; correct H note |
| Profile plot | matplotlib + mpld3 embedded HTML; observed/calc + normalised residual; DASH only | Keep, improve | Interactive two-panel profile chart with zoom, tooltips, export, table; clear non-DASH unavailable state |
| Learning-rate diagnostic plot | matplotlib expander with raw + normalised sweep and guide lines | Keep, improve | Learning-rate result card in monitor/Results with interactive raw/normalised plots and chosen point |
| Structure/plot temp files (`plot*.cif`, HTML, `*_chisqd_*`) | Written/glob-deleted in CWD | Drop | Run-scoped artifact/output files; no CWD temp files or glob cleanup |
| Per-iteration download link ("CIFs for run N") | Base64 data-URL ZIP link rebuilt each iteration; ZIP created in `GALLOP_results` | Improve | Results › Files and header Download archive/best CIF via HTTP artifact endpoints |
| ZIP archive contents | Per-iteration CIFs + settings JSON (+ animation HTML) | Improve | Archive: CIFs, best CIF, settings, request, manifest, log, animation, series; same scientific artifacts + provenance |
| Settings JSON artifact | Written at first iteration, zipped then deleted from CWD | Improve | `settings.json` + `manifest.json` inside run folder and archive; downloadable |
| CIF output files | `*_chisqd_*` files written by minimiser, archived/deleted | Keep, improve | `outputs/cifs/` per-iteration and best CIF, clean names, indexed in manifest |
| "View previous results" browser | Sidebar dates grouped year-month/date, checkboxes, ZIP links; invalid entries fixed in lane | Improve | Runs › History + Library › Archives; legacy `GALLOP_results` reader (optional) |
| Initial structure info tables (GALLOP params, data, unit cell, DoF) | Post-Solve expanders | Improve | Setup › Structure/Review live; Results › Provenance/Summary |
| Hardware display in info table | "Auto" maps to cuda device 0 name or CPU; doesn't show device for other selections | Improve | System readiness + Hardware card + resolved backend/device in Review/Provenance |
| Result metadata/fallback note | Warning shown once in reporter | Improve | Persistent warning + manifest/results provenance |

#### A.7 Anything deliberately dropped or not carried forward

| Item | Why dropped/rationale | Replacement |
|---|---|---|
| Streamlit rerun/session model and `Reset GALLOP` dependency | Root cause of state loss and fragile workflows | Server-side draft/run state; explicit discard/reset actions |
| CWD uploads, `*_chisqd_*` glob cleanup, CWD ZIP creation, base64 data-URL downloads | Data-loss risk, pollution, page bloat, weak large-file handling | Workspace uploads/snapshots; HTTP artifact downloads; run folders |
| Separate comma-string restraint editing with count inputs | Error-prone, duplicated representation vs typed `Restraint` | Structured restraint table bound to typed restrain list |
| User-facing "Remove uploaded files once no longer needed" | CWD cleanup concern; unnecessary once staging is managed | Automatic workspace lifecycle/retention policy |
| Dead Instructions/`help.md` relative read | Broken/unreachable | In-app Help & Docs |
| Multi-GPU "no progress bars" warning as a dead-end note | Leaves users blind | Aggregate progress + explicit limitation + device metadata |
| Silent H-torsion override and invalid PO-axis/device-split inconsistencies | Surprise behaviour; can run unintended configuration | Explicit conflict resolution and blocking inline validation |
| Indefinite Streamlit support | Maintenance and dependency cost; two UI contracts | Clean retirement after parity gate |

### Appendix B — Glossary of domain and product terms

| Term | Meaning in this product |
|---|---|
| **PXRD / powder diffraction data** | Diffraction intensity data collected on a powder sample; prepared for GALLOP via Pawley/intensity extraction in DASH, GSAS-II, TOPAS, or SHELX HKLF4 input. |
| **SDPD** | Structure determination from powder diffraction data: finding the crystal structure consistent with powder intensities. |
| **Pawley refinement** | Whole-pattern fit producing integrated intensities and a covariance matrix; GALLOP consumes prepared output from DASH, GSAS-II, or TOPAS. |
| **χ² / chisqd** | The objective GALLOP minimises. Internal code spelling is canonical `chisqd`; the UI displays χ² and explains intensity χ² vs profile χ² in context. |
| **Intensity χ²** | Weighted disagreement between observed and calculated integrated intensities over selected reflections. |
| **Profile χ²** | DASH-only option that also compares a calculated diffraction profile to observed profile data; reported with a ratio to the Pawley χ². |
| **Reflection / HKL** | A diffraction peak indexed by Miller indices h, k, l; reflections are selected/subsampled by `reflection_percentage` and a correlation cutoff. |
| **Resolution / d-spacing** | Smallest/last-reflection spacing used; shown alongside reflection count so users know data range. |
| **Space group and setting** | Symmetry of the crystal structure; GALLOP handles standard and non-standard settings and records the resolved group/setting in provenance. |
| **Unit cell** | a, b, c, α, β, γ and volume describing the lattice; shown before launch and in results. |
| **Z-matrix / fragment** | Text description of a molecular fragment's internal geometry and rotatable degrees of freedom (DASH `MakeZmatrix` format or Gaussian-compatible); one or more fragments form the asymmetric unit. |
| **DoF (degrees of freedom)** | Refineable external (position/orientation) and internal (torsion) coordinates contributed by each fragment; total DoF is shown in Setup and manifests. |
| **Z′ (Z-prime)** | Number of formula units in the asymmetric unit; used with torsion shadowing. |
| **Torsion / torsion angle** | Dihedral angle around a bond; a refineable internal DoF and a restraint target (in degrees). |
| **Distance / angle restraint** | User-supplied target for an interatomic distance (Å) or angle (degrees) with a weight, used to bias the optimisation objective. |
| **Restraint weight type** | How restraint penalties are scaled relative to χ²: `chisqd`, `min_chisqd`, or `constant`. |
| **PO correction / PO axis** | Preferred orientation (March–Dollase-style) correction using a Miller-index axis, when enabled in the calculation. |
| **DW factors (Debye–Waller)** | Atomic displacement parameters; `include_dw_factors` controls whether they enter the χ² calculation; CIF output includes them. |
| **MDB / `.dbf`** | DASH-associated torsion distribution/torsion library file that can seed internal coordinates for initial particles. |
| **PSO / particle swarm optimisation** | Global search combining swarms of particles; GALLOP interleaves PSO updates with local optimisation. |
| **Swarm / subswarm / particle** | A population is split into independent swarms (subswarms) of particles; `n_swarms × swarm_size` = total particles. |
| **Local optimisation (LO)** | Gradient-based refinement of each particle's external/internal DoF for `n_LO_iters` steps using a learning rate and scheduler. |
| **Learning rate / multiplication factor / schedule** | Step size for local optimisation; the search can auto-select it; schedules include 1cycle, sqrt, constant; 1cycle uses cooldown iterations. |
| **Loss function** | How particle χ² values are aggregated for optimisation (`sum`, `sse`, `xlogx`). |
| **Torsion shadowing** | Optional technique that enables extra torsional exploration for `shadow_iters` iterations with Z′ scaling, then removes it and perturbs internal coordinates. |
| **Global update / randomise worst** | PSO communication/exploration controls: periodic all-swarm update, and periodic re-randomisation of the worst-performing particles. |
| **c1 / c2 / inertia / vmax** | PSO velocity update parameters and velocity limiting. |
| **ASU** | Asymmetric unit; PSO handling uses symmetry/minimal-image matching to place particles consistently. |
| **PERM** | Optional identical-fragment permutation handling in PSO (default off). |
| **Angles vs sincos representation; quaternion correction; Haar init; clamp fraction** | Expert PSO representation/symmetry options exposed in Expert settings; defaults come from `RunSettings`. |
| **Backend: reference / compile / fused** | Numerical execution tier: eager reference path, `torch.compile` compile tier, or Triton fused kernels on capable CUDA; `auto` selects safely with fallback. |
| **Resolved backend** | The actual backend(s) used after capability resolution (e.g. `reference`, `fused`, `reference+fused`), recorded per run. |
| **Triton** | Optional GPU kernel package enabling fused paths; absent on CPU/unsupported hosts. |
| **Multi-GPU / particle split** | Running one local-optimisation iteration split across multiple CUDA devices by particle percentages. |
| **GPU OOM** | GPU out-of-memory failure during optimisation; recover by reducing particles/reflections, using the memory warm-up option, or changing device. |
| **GALLOP run / Run / Solve** | In this plan, a **Run** is one launched computation (Runner invocation); `n_GALLOP_runs` counts independent **GALLOP runs** within it, each with own swarm initialisation. |
| **Iteration / LO step** | One outer GALLOP iteration (local optimisation + swarm update + bookkeeping); one inner local-optimiser step. |
| **Workspace / Draft / Preset / Artifact** | Workspace = server-side project folder; Draft = editable setup; Preset = saved settings+launch bundle; Artifact = run output/provenance file. |
| **Manifest** | Machine-readable provenance file for a Run: inputs/hashes, settings/request snapshots, versions, device/backend, warnings, outcome, artifact index. |
| **Legacy `GALLOP_results`** | Current CWD-relative date/ZIP output folder; supported read-only in Archives during transition. |
| **`.gpx`** | GSAS-II project file, a Python pickle; must be treated as untrusted code execution risk. |

### Appendix C — References to inspected code, tests, docs and lane inputs

| Inspected item | Path | What it establishes for this plan |
|---|---|---|
| Current Streamlit app entry | `src/gallop/app/streamlit/main.py` (and lane equivalent at `a29b305`) | Two-mode shell, Solve flow, Runner/Reporter integration, OOM/error handling, layout |
| Streamlit reporter (lane) | `lane/app-runner:src/gallop/app/streamlit/reporter.py` | Progress callbacks, learning-rate plot, live result placeholders, archive/download link creation, fallback warnings |
| Streamlit settings widgets | `src/gallop/app/streamlit/settings.py` | All widget controls, defaults handling, load/save paths/platform dirs, validation quirks |
| Streamlit files/upload/archive | `src/gallop/app/streamlit/files.py` | Accepted extensions, example paths, CWD file handling, ZIP naming/contents, settings-field map, base64 download link |
| Streamlit structure/restraints/request | `src/gallop/app/streamlit/structure.py` | Name derivation, restraint parsing, RunRequest construction, H-torsion handling, profile use |
| Streamlit plots/viewer | `src/gallop/app/streamlit/plots.py` | Swarm chart, py3Dmol viewer/filtering, profile plot/stats, animation use |
| Streamlit results browser | `src/gallop/app/streamlit/results.py` | `GALLOP_results` date/ZIP listing and downloads |
| Streamlit sidebar/info/reset | `src/gallop/app/streamlit/sidebar_ui.py` | Reset session, GPU warm-up, display info tables |
| Streamlit text/iter status | `src/gallop/app/streamlit/text.py` | Event suffix strings for monitor/event model |
| Streamlit launcher | `src/gallop/app/streamlit/launcher.py` | `gallop-ui` behaviour and packaging expectations |
| Streamlit package exports | `src/gallop/app/streamlit/__init__.py` | Lazy import boundary and old helper surface |
| Typed settings/config | `src/gallop/config/settings.py`, `request.py`, `restraints.py`, `__init__.py` | `RunSettings` sections/defaults/constraints, `UIState`, `RunRequest`, `RunSummary`, `Restraint` union, load/save functions |
| Defaults document | `src/gallop/user_settings/Default.json` | Canonical shipped defaults snapshot |
| Runner/Reporter API (lane) | `lane/app-runner:src/gallop/api/runner.py` | Run loop, Reporter protocol, ProgressUpdate/LearningRateSearch, metadata/fallback, multi-GPU orchestration, OOM classification, lifecycle anchor |
| Multi-GPU backend | `src/gallop/api/multigpu.py` | Device split, spawn pool, result merging, progress limitations |
| Result carriers/conversion | `src/gallop/result.py`, `src/gallop/api/results.py` | Lightweight `RunSummary`, heavy `RunResult`, `run_settings_to_settings` mapping |
| IO boundary/result writers | `src/gallop/io/{registry,results,zmatrix,cif_writer}.py`, `src/gallop/report/viz.py` | Source parsing, CIF/trajectory/animation writers to reuse, `PxrdData`/Z-matrix/CIF validation |
| Core library/optimiser | `src/gallop/core/*`, `src/gallop/optim/*` | Boundaries to preserve (no UI/HTTP in core; Runner owns loop) |
| Packaging/optional extras | `pyproject.toml` | `ui`/`cuda` extras, Streamlit pin, `gallop-ui` entry point, package data layout |
| README and data-preparation guidance | `README.md` | DASH/GSAS/TOPAS/SHELX requirements, Z-matrix format/troubleshooting, cloud/local usage, migration table |
| Help placeholder | `help.md` | Currently empty placeholder; rationale for real Help screen |
| Changelog release context | `CHANGELOG.md` | v0.2.0 hard-break API, typed settings/results, backend semantics, launcher/UI changes, known issues/trade-offs |
| Current UI tests | `tests/app/*.py` (refactor + lane) | Behavioural pins for settings/files/structure/plots/launcher/reporter; demonstrate AppTest/stub ceiling and what new tests must cover |
| Testing plan/defect history | `plans/testing_plan.md` | Historical UI defects (CWD overwrite/delete, ZIP naming, angle restraint ambiguity, settings save location, results browser crash, unreachable help), prior test strategy |
| Plan/TODO state | `plans/plan.md`, `plans/TODO.md` | Repository rules/boundaries, optional UI extraction history, constraint that core stays UI-free, remaining maintainer decisions |
| Final app-runner lane | `/home/mark/Documents/gallop-refactor-lane-apprunner` at `a29b305` | Near-final Streamlit-through-Runner behaviour treated as parity baseline; differences from `refactor` noted throughout this plan |

### Appendix D — Quick product checklist for reviewers

- **Every current control is either in Appendix A with a home, or deliberately dropped with rationale.** (Search Appendix A before approving new UI scope.)
- **The run loop stays in `Runner`.** The server supervises; it does not optimise.
- **No CWD writes, no base64 downloads, no session-state dependency, no `pkill`.**
- **Advanced/expert settings are discoverable and validated, not hidden or silently overridden.**
- **Every run is self-describing:** settings, request, inputs/hashes, resolved backend, warnings, logs, artifacts.
- **Parity gate is passed before Streamlit is removed.**
- **All new UI work is measured against the success metrics in §1.6 and the risks/decisions in §9.**
