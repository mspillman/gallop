import { useMemo, useState } from 'react';
import { useApp } from '../state';
import { useRoute } from '../router';
import { Badge, Button, Card, CopyButton, EmptyState, Field, SelectInput, TextInput } from '../components/ui';
import { Icon, type IconName } from '../components/Icon';
import { enumOptionLabel, formatBytes, formatValue } from '../utils';

type HelpTopic =
  | 'quickstart'
  | 'data'
  | 'restraints'
  | 'settings'
  | 'results'
  | 'troubleshooting'
  | 'diagnostics';

const TOPICS: { id: HelpTopic; label: string; icon: IconName }[] = [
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
            Offline in-app reference for the GALLOP browser UI: workflows, data preparation, settings and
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
            <p>From the installed package (loopback-only by default):</p>
            <pre className="code-block">gallop-ui --port 8765</pre>
            <p>
              The server writes workspaces under the platform user workspace root (see Diagnostics for the exact path;
              override with <code>--workspace-root</code> or <code>GALLOP_UI_WORKSPACE_ROOT</code>) and serves the built
              frontend from the package's <code>gallop/ui/static</code> (source checkout:{' '}
              <code>src/gallop/ui/static</code>).
            </p>
          </li>
          <li>
            <strong>Or develop the frontend with hot reload</strong>
            <p>Terminal A: backend on port 8765. Terminal B:</p>
            <pre className="code-block">cd ui/frontend &amp;&amp; npm run dev</pre>
            <p>
              Vite serves <code>http://127.0.0.1:5173</code> and proxies <code>/api</code> to port 8765.
            </p>
          </li>
          <li>
            <strong>First run in under a minute</strong>
            <p>
              Start → <em>Use in Setup</em> on an example (or <em>New run</em> to upload files) → review Data, Structure
              &amp; restraints and Search &amp; hardware → check the Performance check panel (Performance tuning is
              Auto by default) → Review &amp; launch. Open Results to inspect the structure, convergence, swarm plot,
              profile and downloads.
            </p>
            <p className="field-hint">
              The separate <em>Solve with defaults</em> action on Start loads the example and launches it immediately
              with library defaults, skipping Setup and the preset choice.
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
gallop-ui --no-browser --port 8765
# on your laptop
ssh -L 8765:127.0.0.1:8765 user@server
# then open http://localhost:8765/`}
        </pre>
        <p className="field-hint">
          The UI defaults to <code>127.0.0.1</code>. A non-loopback <code>--host</code> is allowed with a warning,
          but token authentication for non-loopback binding is not implemented — use an SSH tunnel or trusted network
          only. Runs execute in a separate spawned worker process supervised by the server, so closing the laptop or
          refreshing the page does not stop them.
        </p>
      </Card>
      <Card title="Keyboard shortcuts">
        <div className="table-scroll">
          <table className="data-table">
            <tbody>
              <tr><th><kbd>?</kbd></th><td>Open this shortcuts overlay (outside text inputs)</td></tr>
              <tr><th><kbd>Esc</kbd></th><td>Close dialogs, drawers and the shortcut overlay</td></tr>
              <tr><th><kbd>Alt</kbd> + <kbd>←</kbd>/<kbd>→</kbd></th><td>Move between Setup steps (ignored while typing in text fields or while a dialog or drawer is open)</td></tr>
              <tr><th><kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd></th><td>Launch the draft run from any Setup step when it is ready (ignored while typing in text fields or while a dialog or drawer is open)</td></tr>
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
          The UI stores uploads with name-and-content-addressed IDs (the same bytes under two different names are
          stored separately) and restores original filenames inside a scratch staging folder for validation and inside
          each run's <code>inputs/</code> snapshot, so DASH's relative file references resolve without writing to the
          process CWD. Uploads are capped at 50 MB per file.
        </p>
      </Card>
      <Card title="GSAS-II">
        <p>
          GSAS-II project files use the <code>.gpx</code> extension. <strong>.gpx is a Python pickle stream</strong>:
          opening it can execute arbitrary code. Only use trusted files. The UI blocks structure parsing and launch
          until the trust notice is acknowledged for every current <code>.gpx</code> file. The acknowledgement is
          content-bound to each file's SHA-256 (<code>gsas_pickle:&lt;sha256&gt;</code>) in draft/snapshot state, so
          replacing a file requires a fresh acknowledgement.
        </p>
        <p>
          GSAS-II runs optimise integrated intensities. If the project file contains a stored powder profile, Results ›
          Profile displays it as a static observed/calculated profile; profile χ² optimisation and ratio to Pawley are
          DASH-only.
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
          The UI parses these through the same registered <code>gallop.io</code> parsers; no external datasets are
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
          Z-matrix defines a refinable torsion through hydrogen atoms, removal would invalidate that torsion. Setup
          blocks and asks for an explicit choice:
        </p>
        <ul className="help-list">
          <li><strong>Include hydrogens for this run</strong> — overrides Remove H atoms for this run and records the override in provenance.</li>
          <li><strong>Cancel and regenerate the Z-matrix</strong> — keep H removal on and regenerate with non-hydrogen atoms first.</li>
        </ul>
        <p>
          To regenerate: generate a CIF from the fragment, order all non-H atoms first, then regenerate the Z-matrix with{' '}
          <code>makeZmatrix.exe</code> (bundled with DASH). See the README data-preparation guidance for the same procedure.
        </p>
        <p>
          Duplicate atom labels in uploaded Z-matrices (within one file or across fragments) are auto-renamed with
          numeric suffixes so labels stay unique, with an on-page warning summarising the changes. Auto-generated ring
          distance restraints use exact per-Z-matrix atom indices and filename selectors, so they do not depend on
          label uniqueness.
        </p>
      </Card>
      <Card title="Ring flexibility (breaking ring-closing bonds)">
        <p>
          Z-matrix bond connections form a spanning tree, so ring-closing bonds are inferred from geometry and shown
          in the structure preview. In Structure &amp; restraints, enable <strong>Highlight ring bonds</strong> to
          highlight those inferred closures. Select a highlighted bond from the list; atom picking in the viewer
          stays available.
        </p>
        <p>
          <strong>Break ring bond</strong> opens the ring by marking one non-hydrogen ring torsion as refinable: the
          Z-matrix atom order, labels, coordinates and other connections are preserved, internal degrees of freedom
          increase by one, and the inferred ring-closing bond disappears from the preview. The original uploaded
          Z-matrix is preserved: the opened result is stored as a derived draft file marked <strong>Ring opened</strong>
          with a <strong>Restore original</strong> action in the fragments table. You can optionally add a distance
          restraint across the opened ring using the current distance between the two ring-bond atoms and the source
          Z-matrix selectors; additional angle, distance or torsion restraints can be added in the restraint editor
          below. Selecting a ring bond is done from the ring-bond list; atom picking in the viewer continues to work
          normally.
        </p>
        <p className="field-hint">
          This is limited to detected single ring-closing bonds; arbitrary bond deletion or topology editing is not
          supported. Rings that already contain a refinable torsion are shown open and are not listed as ring-closing
          bonds.
        </p>
      </Card>
      <Card title="Typed restraints">
        <p>
          Restraints are stored directly in <code>settings.optimiser.restraints</code> as typed <code>Restraint</code>{' '}
          entries — the legacy comma-string representation is not used by the draft flow.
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
          are flagged inline and block Launch. Z-matrix selectors (<code>zm1..zm4</code>) are generated automatically
          for ambiguous labels or multi-fragment picks and preserved with the restraint; manual selector editing is not
          exposed.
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
          {count} field{count === 1 ? '' : 's'} shown across {filtered.length} section{filtered.length === 1 ? '' : 's'}.
          All <code>RunSettings</code> fields reported by the server schema are listed here. Their controls live across
          Setup: structure temperature, hydrogen handling and restraints in Structure &amp; restraints, and the
          remaining search, hardware and local-optimiser fields in Search &amp; hardware at their
          Standard/Advanced/Expert disclosure level. Structure temperature sits in a fixed Advanced disclosure on
          Structure &amp; restraints regardless of the selected Setup detail level, and the Search &amp; hardware
          hidden-change count excludes cross-step fields such as temperature and restraints. The <code>array</code>{' '}
          learning-rate schedule is internal to the learning-rate finder and is not offered for persisted run
          settings; use <code>1cycle</code>, <code>sqrt</code> or <code>constant</code>.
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
                      Options:{' '}
                      <code className="mono">
                        {field.options.map((option) => enumOptionLabel(field, option)).join(', ')}
                      </code>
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
          <li><strong>Best χ² with H</strong> — reference intensity χ² recomputed with all hydrogens included in the reference calculation.</li>
          <li><strong>Profile χ²</strong> — DASH-only rescaled profile χ² comparing calculated and observed profiles. GSAS-II runs do not compute profile χ².</li>
          <li><strong>Ratio to Pawley</strong> — DASH-only profile χ² divided by the Pawley refinement χ² from the input <code>.sdi</code>; a value near 1 indicates a fit close to the Pawley baseline.</li>
          <li><strong>ΔI/σ residual</strong> — normalised profile residual; flat noise around zero indicates a good fit.</li>
          <li><strong>GSAS-II static profile</strong> — Results › Profile plots the observed and calculated profile stored in the input <code>.gpx</code> when available. It is not a per-iteration profile and has no profile χ² or ratio; intensity χ² remains in Convergence and Iterations.</li>
        </ul>
      </Card>
      <Card title="Degrees of freedom and particles">
        <p>
          Each fragment contributes translational/rotational and internal (torsion) degrees of freedom. Displayed DoF
          removes one redundant rotational DoF when four rotation DoF apply. Total particles = swarms × particles per
          swarm; every particle is one trial structure evaluated by local optimisation.
        </p>
      </Card>
      <Card title="Learning rate and PSO flags">
        <ul className="help-list">
          <li><strong>Learning-rate search</strong> — optional pre-run sweep chooses a learning rate (and optionally multiplication factor). It runs as a distinct phase before iterations.</li>
          <li><strong>Loss function</strong> — combines per-particle χ² (χ<sub>i</sub>) with its weighted restraint penalty p<sub>i</sub> (<code>chisqd</code>: χ<sub>i</sub> × restraint penalty; <code>min_chisqd</code>: min χ² × restraint penalty; <code>constant</code>: fixed penalty). <code>sum</code> = Σ(χ<sub>i</sub> + p<sub>i</sub>); <code>sse</code> = Σ(χ<sub>i</sub>²) + Σp<sub>i</sub>; <code>xlogx</code> = Σ(χ<sub>i</sub> log χ<sub>i</sub> + p<sub>i</sub>) with χ clamped at 0; <code>log_sum</code> = log(Σ(χ<sub>i</sub> + p<sub>i</sub>)); <code>log_mean</code> = log(mean(χ<sub>i</sub> + p<sub>i</sub>)).</li>
          <li><strong>Learning-rate schedule array</strong> — <code>array</code> is used internally by the learning-rate finder and is not intended for persisted run settings; choose <code>1cycle</code>, <code>sqrt</code> or <code>constant</code>.</li>
          <li><strong>Global update / randomise worst</strong> — periodic PSO events. Global updates start after the first iteration; randomise-worst requires a positive randomise percentage. Markers appear on the convergence chart and iteration table when the events actually trigger.</li>
          <li><strong>Expert PSO flags</strong> — representation (<code>angles</code>/<code>sincos</code>), quaternion correction, Haar init, ASU placement, PERM and clamp fraction were JSON/env-only previously; they are exposed under Expert in Search &amp; hardware.</li>
        </ul>
      </Card>
      <Card title="Backend tiers">
        <ul className="help-list">
          <li><code>reference</code> — eager PyTorch reference implementation; always available.</li>
          <li><code>fused</code> — Triton kernels on CUDA; requires CUDA and Triton.</li>
          <li><code>compile</code> — torch.compile intensity tier; explicit requests have a start-up cost and need the Inductor/C++ toolchain.</li>
        </ul>
        <p className="field-hint">
          Auto resolves per domain: geometry and intensities use <code>fused</code> on CUDA with Triton. Without Triton,
          geometry resolves to <code>reference</code> while intensities may use <code>compile</code> on CUDA when{' '}
          <code>allow_compile</code> and the toolchain are available (resolved as <code>reference+compile</code>). On
          CPU, Auto uses <code>reference</code> for both domains. The Hardware card in Search &amp; hardware previews resolved
          geometry/intensity backends and blocks incapable explicit requests.
        </p>
      </Card>
      <Card title="Performance tuning: particles and CUDA kernel blocks">
        <p>
          Search &amp; hardware has a Standard-level master switch, <strong>Performance tuning: Auto
          (recommended)</strong>, which is on by default. It sets automatic particle-count sizing
          (<code>pso.particle_count_mode = auto_throughput</code>), automatic CUDA kernel sample blocks
          (<code>backend.triton_block_mode = auto</code>) and automatic intensity CUDA kernel blocks
          (<code>backend.intensity_triton_blocks = auto</code>). Turning it off selects manual particle counts and
          manual/tested CUDA kernel block sizes. Individual overrides live under Advanced/Expert; mixed modes show a
          <em>Custom</em> status and the master switch can re-enable all Auto or turn all off.
        </p>
        <ul className="help-list">
          <li>
            <strong>Effective particles</strong> — total particles = swarms (<code>n_swarms</code>) × particles per swarm
            (<code>swarm_size</code>). In Auto mode the manual Swarms field is hidden and ignored: Auto keeps particles
            per swarm fixed and chooses the number of whole swarms. Plan, the readiness rail and Review show the
            effective resolved population (e.g. “12,000 particles (12 swarms × 1,000 per swarm)”) — never a
            requested-versus-selected arrow — and show “Auto — pending (1,000 per swarm)” before an estimate exists or
            when the stored estimate is stale. The Run monitor shows “Auto — resolving…” until a resolution or
            fallback has been recorded, or “Auto — not resolved (run ended before tuning completed)” if the run
            reaches a terminal status first.
          </li>
          <li>
            <strong>Auto particle count</strong> measures throughput per local-optimiser step (particles evaluated per
            second by local-optimisation steps) across a whole-swarm candidate grid on a single CUDA device, repeats
            the measured candidate sequence across several alternating-order passes (three by default, combining timed
            samples per candidate) and selects the candidate with the highest measured combined per-step throughput
            (argmax; ties prefer the smaller candidate). Predicted iteration time is specifically the local-optimisation phase
            estimate (local-optimisation steps × median local step; <code>n_LO_iters</code>), labelled as such; any total run estimate covers
            that phase only and excludes learning-rate search and PSO overhead. Auto does not add internal local-step
            chunking and does not tune multi-GPU particle splits.
          </li>
          <li>
            <strong>Device limits and fallback</strong> — automatic particle count tuning requires a single CUDA device.
            On CPU or multi-GPU runs validation emits a non-blocking warning and preparation falls back to the
            configured counts, clamped to a positive <code>auto_max_particles</code> cap when one is set, with fallback
            provenance; it does not fail the run. Choose a single CUDA device or turn Performance tuning off when you
            want to select counts yourself. The Multiple GPUs device choice is only offered when at least two CUDA
            devices are available on the host.
          </li>
          <li>
            <strong>CUDA kernel blocks</strong> — Auto measures block sizes for the fused geometry, restraint and
            Z-matrix CUDA kernels and intensity kernel tiles for this structure and device. On CPU, reference backends
            or unsupported hardware it falls back to tested defaults and records a warning instead of failing the run.
            Manual values always win. “Triton” labels in <code>backend.*</code> identifiers are internal technical
            names; the UI calls them CUDA kernels.
          </li>
          <li>
            <strong>Performance check (Estimate and Recompute)</strong> — the Performance check panel resolves the
            current draft without launching a run, mutating the draft or running automatically when Review opens.
            <em>Estimate</em> reuses cached probe results when available; <em>Recompute ignoring cache</em> forces a
            fresh measurement. Particle probing uses a best-effort <code>pso.auto_probe_seconds</code> budget (30 s by
            default) checked between probe steps and candidates; it does not preempt a prepare, compile or single timed
            step. CUDA kernel block tuning may additionally probe and cache on first use with separate per-family
            budgets (candidate timeout, per-family time budget, warm-up and repeats), so the whole estimate is not
            promised to finish within the particle budget. Only one estimate probe runs at a time. <em>Stop waiting</em>{' '}
            only stops waiting for the estimate in this panel: a server-side probe already in flight may finish and fill
            the tuning cache, and a later estimate may wait behind it. Both actions are disabled while blocking
            validation issues remain or while a run is active or queued anywhere on this host (the server also returns
            a structured 409 if a run becomes active before the request starts). Launching or rerunning while an
            estimate probe is in flight is rejected with a structured 409 <code>estimate_in_progress</code> until the
            probe finishes. The summary shows effective particles,
            throughput per local step,
            estimated local-optimisation time per iteration, total estimated local-optimisation time (with the
            local-phase caveat), peak memory, source/cache age, stopping reason, sample count/dispersion (MAD/range) and
            probe-versus-run CUDA kernel block match diagnostics (the particle probe is repeated with the resolved
            CUDA kernel blocks when auto-tuning selects different blocks); candidate/family tables, probe configuration and
            per-family details are behind “How these numbers were measured”.
          </li>
          <li>
            <strong>Stale estimates</strong> — the last estimate stays visible in the Performance check panel marked
            stale when performance-relevant settings change (device, particle mode/counts, reflections/profile,
            loss/local-optimiser settings, restraints, backend/CUDA kernel settings and structure inputs). Shared
            effective summaries (Plan, Search population, Readiness and Review) ignore stale resolutions and show the
            current Manual counts or “Auto — pending” instead, and stale total local-optimisation time is marked stale
            rather than presented as effective. The stored estimate is cleared when the draft is reset or replaced by
            an example/duplicate. Harmless edits such as structure name, seed or run/iteration counts do not invalidate
            the estimate; use Estimate to refresh from cache or Recompute ignoring cache for a fresh probe.
          </li>
          <li>
            <strong>Cache and provenance</strong> — probe results persist under the workspace{' '}
            <code>tuning_cache/</code> directory keyed by hardware, runtime, structure and performance-relevant
            settings, so an estimate is reusable by the actual run when settings match and any backend/CUDA kernel
            setting change invalidates it. Resolved effective values and provenance (source manual/cache/probe/fallback,
            cache key/age, fallback reason, stop reason, sample dispersion, probe versus run kernel blocks, timing and
            memory) are frozen into the run snapshot and manifest at launch or preparation.
          </li>
          <li>
            <strong>Monitor</strong> — runs with Auto modes can pass through a tuning preparation phase (shown in the
            active-run pill and monitor) and stream a <code>tuning.resolved</code> event. The monitor’s Performance
            tuning card is collapsed to a summary line by default and opens automatically on fallback or warning; it is
            suppressed when no tuning work occurred (manual particles and non-auto CUDA kernel modes). A terminal run
            with Auto modes and no recorded resolution states that automatic tuning was not resolved instead of showing
            a resolving banner.
          </li>
        </ul>
      </Card>
      <Card title="Presets and draft-specific data">
        <p>
          Presets store a full settings document plus launch options. When you save a preset while the draft has
          restraints and/or a data-collection temperature set, the save dialog warns you and lets you exclude either or
          both from the saved preset; the current draft is never changed by that choice. Structure name is excluded by
          default unless you opt in, and non-default launch options can also be excluded when saving. Applying a preset
          from Setup or the Presets screen always opens a diff preview: fields the preset sets, fields that will be
          reset because the current draft differs from the preset while the preset matches <code>Default.json</code>,
          launch-option changes, and warnings when restraints, collection temperature, a structure-name replacement or
          automatic performance tuning modes would be removed or changed. Applying can be undone from the toast.
        </p>
      </Card>
      <Card title="UI limits">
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
          When CUDA or host memory runs out, the worker exits cleanly, the run becomes <strong>Failed</strong> with an
          OOM panel, and completed iterations/artifacts are preserved. Concrete actions are listed in the panel, and the{' '}
          <em>Duplicate with reduced load</em> action creates a new draft (in the run's workspace, even when you are
          viewing another workspace) with particle count switched to Manual at up to half of the previous effective
          population where it can be reduced (a 1-particle population cannot be halved further; resolved values are
          used when available, so Auto cannot re-select the same or a larger count), the reflection percentage halved
          and capped at 50% without raising values already below the floor, Auto particle/memory caps lowered without
          raising existing lower limits, and memory warm-up enabled. Memory warm-up is an Expert setting under Search
          &amp; hardware › Hardware and is also flagged on that card; the duplicate is never auto-launched.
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
          Completed iterations are always preserved. Only one run computes at a time; launching while another run is
          active queues the new run automatically behind it. If the server restarts mid-run, startup marks stale runs{' '}
          <strong>Interrupted</strong> with inputs and artifacts intact and writes a final log and manifest; duplicate
          or rerun to start a new run.
        </p>
      </Card>
      <Card title="Performance tuning fallback">
        <p>
          Performance tuning defaults to Auto for particle count and CUDA kernel block sizes. On CPU, multi-GPU runs,
          reference backends or unsupported hardware, preparation falls back without failing the run: automatic particle
          count uses the configured population, clamped to a positive <code>auto_max_particles</code> cap when set, and
          automatic CUDA kernel blocks use tested defaults. Validation shows a
          non-blocking warning and the monitor/provenance records fallback reasons. Turn the Performance tuning master
          switch off (or set the individual Advanced/Expert modes) to silence the fallback warnings, or select a single
          CUDA device with fused kernels to enable probing. Use <em>Recompute ignoring cache</em> in Setup to bypass a
          stale cached probe.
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
          All state lives under the workspace root (see Diagnostics for the current path):
        </p>
        <pre className="code-block">{`<workspace-root>/
├── workspaces/<workspace-id>/
│   ├── meta.json
│   ├── uploads/                 # stored uploads + index.json
│   ├── draft.json               # versioned draft run
│   └── runs/<run-id>/
│       ├── inputs/              # original-name snapshot of exact run inputs
│       ├── request.json
│       ├── settings.json
│       ├── manifest.json        # written at finalisation (including interrupted runs)
│       ├── log.txt
│       ├── worker_output.log
│       ├── snapshot.json
│       ├── events.jsonl
│       ├── work/                # optimiser scratch
│       └── outputs/             # cifs/, series/, best CIF, archive ZIP
└── library/
    ├── presets.json             # user presets
    └── settings/*.json          # settings documents importable in Setup`}</pre>
        <p className="field-hint">
          Nothing is written to the process CWD; downloads are normal HTTP endpoints. See <code>ui/README.md</code> for
          the full workspace layout and API summary.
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
              <dt>UI limits</dt>
              <dd>
                <ul className="plain-list">
                  {Object.entries(system.ui_limits).map(([key, enabled]) => (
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
            Re-validate current draft run
          </Button>
        </div>
      </Card>
      <Card title="About GALLOP UI">
        <p>
          This browser UI is the primary interface for GALLOP. Scientific execution stays in{' '}
          <code>gallop.api.Runner</code>; the FastAPI server under <code>gallop.ui</code> is a thin typed adapter
          around it.
        </p>
        <p className="field-hint">
          Implemented: workspace draft runs and uploads, packaged examples, parse-only validation and structured issues,
          structured restraints, full settings metadata with Standard/Advanced/Expert disclosure, preset export/apply
          and settings import with diff preview, supervised runs in a spawned worker with SSE progress, cancellation
          and automatic queueing behind the active run, history, results (structure viewer, convergence, swarm, profile,
          iterations, files), compare (2–4 runs), help and diagnostics. Settings-document save/export and a standalone
          library browser are not exposed in the UI.
        </p>
      </Card>
    </div>
  );
}
