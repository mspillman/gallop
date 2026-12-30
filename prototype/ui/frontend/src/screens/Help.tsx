import { useMemo, useState } from 'react';
import { useApp } from '../state';
import { useRoute } from '../router';
import { Badge, Button, Card, CopyButton, EmptyState, Field, SelectInput, TextInput } from '../components/ui';
import { Icon } from '../components/Icon';
import { formatBytes, formatValue } from '../utils';

type HelpTopic =
  | 'quickstart'
  | 'data'
  | 'restraints'
  | 'settings'
  | 'results'
  | 'troubleshooting'
  | 'diagnostics';

const TOPICS: { id: HelpTopic; label: string; icon: any }[] = [
  { id: 'quickstart', label: 'Quickstart', icon: 'play' },
  { id: 'data', label: 'Data preparation', icon: 'database' },
  { id: 'restraints', label: 'Z-matrices & restraints', icon: 'sliders' },
  { id: 'settings', label: 'Settings reference', icon: 'book' },
  { id: 'results', label: 'Understanding results', icon: 'chart' },
  { id: 'troubleshooting', label: 'Troubleshooting', icon: 'alert' },
  { id: 'diagnostics', label: 'Diagnostics & About', icon: 'cpu' },
];

export function HelpScreen() {
  const { segments, navigate } = useRoute();
  const topicSegment = segments[1] as HelpTopic | undefined;
  const topic: HelpTopic = TOPICS.some((item) => item.id === topicSegment)
    ? (topicSegment as HelpTopic)
    : 'quickstart';

  return (
    <div className="screen help-screen">
      <header className="screen-head">
        <div>
          <h1>Help & docs</h1>
          <p className="screen-sub">
            Offline in-app reference for the GALLOP browser prototype: workflows, data preparation, settings and
            diagnostics.
          </p>
        </div>
      </header>
      <div className="help-layout">
        <nav className="help-nav" aria-label="Help topics">
          {TOPICS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`help-nav-btn ${topic === item.id ? 'is-active' : ''}`}
              aria-current={topic === item.id ? 'page' : undefined}
              onClick={() => navigate(`/help/${item.id}`)}
            >
              <Icon name={item.icon} size={16} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <div className="help-content">
          {topic === 'quickstart' && <Quickstart />}
          {topic === 'data' && <DataHelp />}
          {topic === 'restraints' && <RestraintsHelp />}
          {topic === 'settings' && <SettingsReference />}
          {topic === 'results' && <ResultsHelp />}
          {topic === 'troubleshooting' && <TroubleshootingHelp />}
          {topic === 'diagnostics' && <DiagnosticsHelp />}
        </div>
      </div>
    </div>
  );
}

function Quickstart() {
  return (
    <div className="stack-md">
      <Card title="Quickstart — local workstation">
        <ol className="help-steps">
          <li>
            <strong>Start the backend server</strong>
            <p>From this worktree (loopback-only by default):</p>
            <pre className="code-block">python prototype/ui/backend/server.py --port 8765</pre>
            <p>
              The server writes workspaces under the platform user workspace root (see Diagnostics for the exact path; override with{' '}
              <code>--workspace-root</code> or <code>GALLOP_UI_WORKSPACE_ROOT</code>) and serves the built frontend from{' '}
              <code>prototype/ui/frontend/dist</code>.
            </p>
          </li>
          <li>
            <strong>Or develop the frontend with hot reload</strong>
            <p>Terminal A: backend on port 8765. Terminal B:</p>
            <pre className="code-block">cd prototype/ui/frontend &amp;&amp; npm run dev</pre>
            <p>
              Vite serves <code>http://127.0.0.1:5173</code> and proxies <code>/api</code> to port 8765.
            </p>
          </li>
          <li>
            <strong>First run in under a minute</strong>
            <p>
              Start → <em>Use the Solve with defaults example</em> → review Data, Structure, Run settings → choose the{' '}
              <em>Quick trial</em> preset (illustrative short run) → Review &amp; launch. Open Results to inspect the
              structure, convergence, swarm plot, profile and downloads.
            </p>
          </li>
        </ol>
      </Card>
      <Card title="Remote server over SSH tunnel">
        <p>
          Bind loopback on the remote host and forward the port from your laptop:
        </p>
        <pre className="code-block">
{`# on the server
python prototype/ui/backend/server.py --no-browser --port 8765
# on your laptop
ssh -L 8765:127.0.0.1:8765 user@server
# then open http://localhost:8765/`}
        </pre>
        <p className="field-hint">
          The prototype defaults to <code>127.0.0.1</code>. A non-loopback <code>--host</code> is allowed with a warning,
          but token authentication for non-loopback binding is deferred — use an SSH tunnel or trusted network only.
          Runs execute in a supervised server process, so closing the laptop or refreshing the page does not stop them.
        </p>
      </Card>
      <Card title="Keyboard shortcuts">
        <div className="table-scroll">
          <table className="data-table">
            <tbody>
              <tr><th><kbd>?</kbd></th><td>Open this shortcuts overlay (outside text inputs)</td></tr>
              <tr><th><kbd>Esc</kbd></th><td>Close dialogs, drawers and the shortcut overlay</td></tr>
              <tr><th><kbd>Alt</kbd> + <kbd>←</kbd>/<kbd>→</kbd></th><td>Move between Setup steps</td></tr>
              <tr><th><kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd></th><td>Launch run from Setup › Review &amp; launch when ready</td></tr>
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

function DataHelp() {
  return (
    <div className="stack-md">
      <Card title="DASH (default, packaged examples)">
        <p>
          A DASH Pawley dataset is a group of sibling files sharing the same stem. Upload or select all of them together:
        </p>
        <ul className="help-list">
          <li><code>.sdi</code> — primary metadata (cell, space group, Pawley χ², referenced file names).</li>
          <li><code>.hcv</code> — reflections and inverse covariance matrix.</li>
          <li><code>.pik</code> — observed profile, baseline peaks and contributing peak counts.</li>
          <li><code>.tic</code> — two-theta positions for reflections.</li>
          <li><code>.dsl</code> — radiation wavelength.</li>
          <li><code>.zmatrix</code> — one or more fragment Z-matrices. Required.</li>
          <li><code>.dbf</code> — optional MDB torsion distributions for internal-coordinate seeding.</li>
        </ul>
        <p className="field-hint">
          The prototype stores uploads with content-addressed names and restores original filenames inside a scratch
          staging folder for validation and inside each run's <code>inputs/</code> snapshot, so DASH's relative file
          references resolve without writing to the process CWD.
        </p>
      </Card>
      <Card title="GSAS-II">
        <p>
          GSAS-II project files use the <code>.gpx</code> extension. <strong>.gpx is a Python pickle stream</strong>:
          opening it can execute arbitrary code. Only use trusted files. The prototype blocks structure parsing and
          launch until the trust notice is acknowledged, and records the acknowledgement in draft/snapshot state.
        </p>
      </Card>
      <Card title="TOPAS and SHELX (experimental)">
        <ul className="help-list">
          <li><strong>TOPAS</strong>: a <code>.out</code> Pawley output plus Z-matrix files.</li>
          <li>
            <strong>SHELX</strong>: an HKLF 4 <code>.hkl</code> reflection file plus either <code>.cif</code> or{' '}
            <code>.ins</code> for cell and space group, plus Z-matrix files.
          </li>
        </ul>
        <p className="field-hint">
          The prototype parses these through the same registered <code>gallop.io</code> parsers; no external datasets are
          bundled or fetched.
        </p>
      </Card>
      <Card title="Packaged examples">
        <ul className="help-list">
          <li><strong>Famotidine form B</strong> — DASH, one flexible fragment (35 atoms, 13 displayed DoF).</li>
          <li><strong>Verapamil hydrochloride</strong> — DASH, chloride ion + flexible verapamil fragment (2 Z-matrices, 22 displayed DoF).</li>
        </ul>
      </Card>
    </div>
  );
}

function RestraintsHelp() {
  return (
    <div className="stack-md">
      <Card title="Z-matrix hydrogen / torsion rule">
        <p>
          When <em>Remove H atoms for speed</em> is on, GALLOP removes hydrogens to reduce degrees of freedom. If a
          Z-matrix defines a refinable torsion through hydrogen atoms, removal would invalidate that torsion. The
          original Streamlit app silently overrode the choice; the new Setup flow blocks and asks for an explicit choice:
        </p>
        <ul className="help-list">
          <li><strong>Include hydrogens for this run</strong> — overrides Remove H atoms for this run and records the override in provenance.</li>
          <li><strong>Cancel and regenerate the Z-matrix</strong> — keep H removal on and regenerate with non-hydrogen atoms first.</li>
        </ul>
        <p>
          To regenerate: generate a CIF from the fragment, order all non-H atoms first, then regenerate the Z-matrix with{' '}
          <code>makeZmatrix.exe</code> (bundled with DASH). See the existing Streamlit guidance for the same procedure.
        </p>
      </Card>
      <Card title="Typed restraints">
        <p>
          Restraints are stored directly in <code>settings.optimiser.restraints</code> as typed <code>Restraint</code>{' '}
          entries — the duplicate comma-string <code>UIState</code> representation is not used by the new draft flow.
        </p>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr><th>Type</th><th>Atoms</th><th>Target</th><th>Weight</th></tr>
            </thead>
            <tbody>
              <tr><td>Distance</td><td>2 labels</td><td>Å</td><td>&gt; 0</td></tr>
              <tr><td>Angle</td><td>4 labels (two bond vectors)</td><td>degrees</td><td>&gt; 0</td></tr>
              <tr><td>Torsion</td><td>4 labels</td><td>degrees</td><td>&gt; 0</td></tr>
            </tbody>
          </table>
        </div>
        <p className="field-hint">
          Atom labels autocomplete from loaded fragment atoms. Invalid labels, malformed rows or non-positive weights
          are flagged inline and block Launch. Advanced Z-matrix selectors (<code>zm1..zm4</code>) are supported by the
          backend contract but not exposed in this prototype editor.
        </p>
      </Card>
      <Card title="Restraint weight type">
        <ul className="help-list">
          <li><code>chisqd</code> — penalty scaled relative to current χ² (default).</li>
          <li><code>min_chisqd</code> — penalty scaled relative to the best particle χ².</li>
          <li><code>constant</code> — fixed penalty weight.</li>
        </ul>
      </Card>
    </div>
  );
}

function SettingsReference() {
  const { schema } = useApp();
  const [query, setQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState('all');
  const filtered = useMemo(() => {
    if (!schema) return [];
    const needle = query.trim().toLowerCase();
    return schema.sections
      .map((section) => ({
        ...section,
        fields: section.fields.filter((field) => {
          if (levelFilter !== 'all' && field.level !== levelFilter) return false;
          if (!needle) return true;
          return (
            field.label.toLowerCase().includes(needle) ||
            field.description.toLowerCase().includes(needle) ||
            field.path.toLowerCase().includes(needle) ||
            section.title.toLowerCase().includes(needle)
          );
        }),
      }))
      .filter((section) => section.fields.length > 0);
  }, [schema, query, levelFilter]);
  const count = filtered.reduce((sum, section) => sum + section.fields.length, 0);

  if (!schema) {
    return <EmptyState icon="book" title="Settings schema loading" />;
  }

  return (
    <div className="stack-md">
      <Card
        title="Settings reference"
        subtitle="Generated from the typed RunSettings schema metadata and packaged Default.json defaults."
        actions={
          <div className="history-filters">
            <div className="search-field">
              <Icon name="search" size={15} />
              <TextInput
                value={query}
                onChange={setQuery}
                placeholder="Search settings: compile, inertia, ASU…"
                aria-label="Search settings reference"
              />
            </div>
            <SelectInput
              aria-label="Filter by disclosure level"
              value={levelFilter}
              onChange={setLevelFilter}
              options={[
                { value: 'all', label: 'All levels' },
                { value: 'standard', label: 'Standard' },
                { value: 'advanced', label: 'Advanced' },
                { value: 'expert', label: 'Expert' },
              ]}
              style={{ width: 140 }}
            />
          </div>
        }
      >
        <p className="field-hint">
          {count} field{count === 1 ? '' : 's'} shown across {filtered.length} section{filtered.length === 1 ? '' : 's'}. Every{' '}
          <code>RunSettings</code> field is reachable in Setup (Standard/Advanced/Expert) or explicitly documented here.
        </p>
      </Card>
      {filtered.map((section) => (
        <Card key={section.id} title={section.title} subtitle={section.description}>
          <div className="settings-ref-list">
            {section.fields.map((field) => (
              <div key={field.path} className="settings-ref-row">
                <div className="settings-ref-head">
                  <strong>{field.label}</strong>
                  <Badge tone={field.level === 'expert' ? 'violet' : field.level === 'advanced' ? 'warning' : 'neutral'}>
                    {field.level}
                  </Badge>
                  <span className="mono settings-ref-path">{field.path}</span>
                </div>
                <p>{field.description}</p>
                <div className="settings-ref-meta">
                  <span>
                    Default: <code className="mono">{formatValue(field.default)}</code>
                  </span>
                  {field.unit && <span>Unit: {field.unit}</span>}
                  {field.min != null && <span>Min: {field.min}</span>}
                  {field.max != null && <span>Max: {field.max}</span>}
                  {field.options && (
                    <span>
                      Options: <code className="mono">{field.options.map((option) => String(option)).join(', ')}</code>
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </Card>
      ))}
      {filtered.length === 0 && (
        <EmptyState icon="search" title="No settings match this search">
          Clear the search or level filter to see all schema fields.
        </EmptyState>
      )}
    </div>
  );
}

function ResultsHelp() {
  return (
    <div className="stack-md">
      <Card title="χ² metrics">
        <ul className="help-list">
          <li><strong>Best χ²</strong> — lowest χ² found across all completed iterations in the run (global best).</li>
          <li><strong>Best χ² with H</strong> — reference intensity χ² computed with hydrogens included, matching the existing app's profile statistics.</li>
          <li><strong>Profile χ²</strong> — DASH-only rescaled profile χ² comparing calculated and observed profiles.</li>
          <li><strong>Ratio to Pawley</strong> — profile χ² divided by the Pawley refinement χ² from the input <code>.sdi</code>; a value near 1 indicates a fit close to the Pawley baseline.</li>
          <li><strong>ΔI/σ residual</strong> — normalised profile residual; flat noise around zero indicates a good fit.</li>
        </ul>
      </Card>
      <Card title="Degrees of freedom and particles">
        <p>
          Each fragment contributes translational/rotational and internal (torsion) degrees of freedom. Displayed DoF
          follows the existing app convention: one redundant rotational DoF is removed when four rotation DoF apply.
          Total particles = swarms × particles per swarm; every particle is one trial structure evaluated by local
          optimisation.
        </p>
      </Card>
      <Card title="Learning rate and PSO flags">
        <ul className="help-list">
          <li><strong>Learning-rate search</strong> — optional pre-run sweep chooses a learning rate (and optionally multiplication factor). It runs as a distinct phase before iterations.</li>
          <li><strong>Loss function</strong> — <code>sum</code>, <code>sse</code>, <code>xlogx</code>, <code>log_sum</code> (log of summed χ²) and <code>log_mean</code> (log of mean χ²) aggregate particle χ² values for local optimisation.</li>
          <li><strong>Global update / randomise worst</strong> — periodic PSO events; markers appear on the convergence chart and iteration table when triggered.</li>
          <li><strong>Expert PSO flags</strong> — representation (<code>angles</code>/<code>sincos</code>), quaternion correction, Haar init, ASU placement, PERM and clamp fraction were JSON/env-only previously; they are exposed under Expert in Run settings.</li>
        </ul>
      </Card>
      <Card title="Backend tiers">
        <ul className="help-list">
          <li><code>reference</code> — eager PyTorch reference implementation; always available.</li>
          <li><code>fused</code> — Triton kernels on CUDA; requires CUDA and Triton.</li>
          <li><code>compile</code> — torch.compile intensity tier; explicit requests have a start-up cost and need the Inductor/C++ toolchain.</li>
        </ul>
        <p className="field-hint">
          Auto resolves to fused on CUDA with Triton, compile on non-Triton CUDA when available, and reference on CPU.
          The Setup Hardware card previews resolved geometry/intensity backends and blocks incapable explicit requests.
        </p>
      </Card>
      <Card title="Prototype limits">
        <ul className="help-list">
          <li>Local-optimiser step progress is streamed during single-device runs; per-device multi-GPU local progress is not yet streamed and multi-GPU runs report aggregate iteration progress only.</li>
          <li>The learning-rate sweep curve and selected rate are saved after the learning-rate phase and shown in Results; live trial progress is streamed in the monitor.</li>
          <li>Trajectory animation playback/HTML artifacts are not generated; the flag is passed through and noted.</li>
          <li>Results structures are per-iteration CIFs written by the optimiser; best CIF copies the lowest-χ² iteration.</li>
        </ul>
      </Card>
    </div>
  );
}

function TroubleshootingHelp() {
  return (
    <div className="stack-md">
      <Card title="Out of memory">
        <p>
          When CUDA or host memory runs out, the worker exits cleanly, the run becomes <strong>Failed</strong> with an OOM
          panel, and completed iterations/artifacts are preserved. Concrete actions are listed in the panel and the
          <em> Duplicate with reduced load</em> action pre-fills a new draft with fewer particles, a lower reflection
          percentage and the memory warm-up enabled (highlighted as changed; never auto-launched).
        </p>
      </Card>
      <Card title="Backend fallback">
        <p>
          If a compile tier falls back during a run, Runner records a fallback note in metadata and the monitor shows a
          persistent warning banner. Provenance and manifest record requested vs resolved backend. No global reset is
          ever required.
        </p>
      </Card>
      <Card title="Cancellation and interrupted runs">
        <p>
          Cancel is available for queued and active runs. Queued cancellation is immediate; active cancellation is
          cooperative at the next iteration boundary with a 5-second grace before controlled process termination.
          Completed iterations are always preserved. If the server restarts mid-run, startup marks stale runs{' '}
          <strong>Interrupted</strong> with inputs and artifacts intact; duplicate or rerun to start a new run.
        </p>
      </Card>
      <Card title="Learning-rate search failure">
        <p>
          A learning-rate failure is reported as its own error code with recovery guidance: switch to a manual learning
          rate, reduce particles/reflections, or change device/backend.
        </p>
      </Card>
      <Card title="Where files live">
        <p>
          All state lives under the workspace root (see Diagnostics for the current path): workspaces under{' '}
          <code>workspaces/&lt;id&gt;/uploads</code> and <code>runs/&lt;run-id&gt;/</code> (inputs, request.json,
          settings.json, manifest.json, log.txt, outputs/cifs, outputs/series, archive ZIP). Nothing is written to the
          process CWD; downloads are normal HTTP endpoints.
        </p>
      </Card>
      <Card title="Reading logs">
        <p>
          The live monitor streams structured worker and supervisor log lines and supports download of the final{' '}
          <code>log.txt</code>. Failed runs include raw error detail under a disclosure and in the run log.
        </p>
      </Card>
    </div>
  );
}

function DiagnosticsHelp() {
  const { system, workspace, refreshValidation } = useApp();
  if (!system) return <EmptyState icon="cpu" title="System diagnostics loading" />;
  const diagnostics = JSON.stringify(system, null, 2);
  return (
    <div className="stack-md">
      <Card
        title="Diagnostics"
        subtitle="Copyable host and server facts for issue reports — no telemetry or network access."
        actions={<CopyButton text={diagnostics} label="Copy diagnostics JSON" />}
      >
        <div className="diagnostics-grid">
          <dl className="review-dl">
            <div>
              <dt>Application</dt>
              <dd>
                {system.app.name} {system.app.version} · GALLOP <span className="mono">{system.runtime.gallop}</span>
              </dd>
            </div>
            <div>
              <dt>Python / platform</dt>
              <dd className="mono">
                {system.runtime.python} · {system.runtime.platform}
              </dd>
            </div>
            <div>
              <dt>Torch / Triton</dt>
              <dd className="mono">
                torch {system.runtime.torch} · triton {system.triton.available ? system.triton.version : 'absent'}
              </dd>
            </div>
            <div>
              <dt>CUDA devices</dt>
              <dd>
                {system.devices.length === 0 ? (
                  'None — CPU mode'
                ) : (
                  <ul className="plain-list">
                    {system.devices.map((device) => (
                      <li key={device.index}>
                        <span className="mono">cuda:{device.index}</span> · {device.name}
                        {device.total_memory_bytes ? ` · ${formatBytes(device.total_memory_bytes)}` : ''}
                        {device.capability ? ` · ${device.capability}` : ''} ·{' '}
                        <Badge tone={device.available ? 'success' : 'danger'}>
                          {device.available ? 'available' : device.reason ?? 'unavailable'}
                        </Badge>
                      </li>
                    ))}
                  </ul>
                )}
              </dd>
            </div>
            <div>
              <dt>Default backend preview</dt>
              <dd className="mono">
                auto → {system.default_backend.resolved ?? 'unavailable'} on {system.default_backend.device ?? '—'} ·
                compile {system.compile.available ? 'available' : 'unavailable'}
              </dd>
            </div>
          </dl>
          <dl className="review-dl">
            <div>
              <dt>Workspace root</dt>
              <dd className="mono path-line">{system.workspace_root}</dd>
            </div>
            {(system.workspace_notices ?? []).length > 0 && (
              <div>
                <dt>Workspace notices</dt>
                <dd>
                  <ul className="plain-list">
                    {(system.workspace_notices ?? []).map((notice, index) => (
                      <li key={`${notice.kind ?? 'notice'}-${index}`}>{notice.message}</li>
                    ))}
                  </ul>
                </dd>
              </div>
            )}
            <div>
              <dt>Current workspace</dt>
              <dd className="mono path-line">{workspace?.path ?? '—'}</dd>
            </div>
            <div>
              <dt>Server bind</dt>
              <dd className="mono">
                {system.server.host}:{system.server.port} · {system.server.loopback ? 'loopback only' : 'non-loopback warning'}
              </dd>
            </div>
            <div>
              <dt>Environment overrides</dt>
              <dd>
                {Object.keys(system.env_overrides).length === 0 ? (
                  'None present'
                ) : (
                  <ul className="plain-list">
                    {Object.entries(system.env_overrides).map(([key, value]) => (
                      <li key={key} className="mono">
                        {key}={value}
                      </li>
                    ))}
                  </ul>
                )}
              </dd>
            </div>
            <div>
              <dt>Prototype limits</dt>
              <dd>
                <ul className="plain-list">
                  {Object.entries(system.prototype_limits).map(([key, enabled]) => (
                    <li key={key}>
                      <Badge tone={enabled ? 'success' : 'neutral'}>{enabled ? 'on' : 'deferred'}</Badge>{' '}
                      <span className="mono">{key}</span>
                    </li>
                  ))}
                </ul>
              </dd>
            </div>
          </dl>
        </div>
        <div className="row-gap-sm">
          <Button variant="secondary" icon="refresh" onClick={() => void refreshValidation()}>
            Re-validate current run draft
          </Button>
        </div>
      </Card>
      <Card title="About this prototype">
        <p>
          This is an isolated, runnable prototype of the browser UI redesign described in{' '}
          <code>plans/ui_redesign_plan.md</code>. It lives entirely under <code>prototype/ui/</code> and does not modify
          the existing Streamlit app, package, tests or plans. Scientific execution stays in{' '}
          <code>gallop.api.Runner</code>; the server is a thin typed adapter around it.
        </p>
        <p className="field-hint">
          Implemented vertical slice: workspace run drafts and uploads, packaged examples, parse-only validation and
          structured issues, structured restraints, full settings metadata with Standard/Advanced/Expert disclosure,
          presets and settings import/export, supervised real CPU runs with SSE progress, cancel/queue, history,
          results (structure viewer, convergence, swarm, profile, iterations, files), compare, library, help and
          diagnostics. Deferred items are documented in the prototype README.
        </p>
      </Card>
    </div>
  );
}
