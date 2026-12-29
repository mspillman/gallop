import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';
import { draftHasContent, useApp } from '../state';
import { Link, useRoute } from '../router';
import { Badge, Banner, Button, Card, EmptyState, Modal, Skeleton, StatusPill } from '../components/ui';
import { Icon } from '../components/Icon';
import type { ExampleSummary, RunSnapshot } from '../types';
import { formatBytes, formatChi, formatDuration, formatRelative, isActiveStatus } from '../utils';

type ExampleAction = 'use' | 'solve';

export function StartScreen() {
  const {
    system,
    examples,
    workspace,
    workspaceId,
    activeRun,
    loadExample,
    quickSolve,
    resetDraft,
    pushToast,
    draft,
    schema,
  } = useApp();
  const { navigate } = useRoute();
  const [recentRuns, setRecentRuns] = useState<RunSnapshot[] | null>(null);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [busyExample, setBusyExample] = useState<{ id: string; action: ExampleAction } | null>(null);
  const [pendingExample, setPendingExample] = useState<{
    id: string;
    name: string;
    action: ExampleAction;
  } | null>(null);
  const [confirmNewRun, setConfirmNewRun] = useState(false);
  const [startingNewRun, setStartingNewRun] = useState(false);
  const [dismissed, setDismissed] = useState<boolean>(() => {
    try {
      return localStorage.getItem('gallop-onboarding-dismissed') === '1';
    } catch {
      return false;
    }
  });

  const loadRuns = useCallback(async () => {
    if (!workspaceId) return;
    try {
      const runs = await api.listRuns({ workspace: workspaceId });
      setRecentRuns(runs.slice(0, 5));
      setRunsError(null);
    } catch (error) {
      setRunsError(error instanceof Error ? error.message : 'Could not load recent runs.');
    }
  }, [workspaceId]);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns, activeRun?.id, activeRun?.status]);

  useEffect(() => {
    if (!activeRun) return;
    const timer = window.setInterval(() => void loadRuns(), 3000);
    return () => window.clearInterval(timer);
  }, [activeRun, loadRuns]);

  const runExampleAction = async (exampleId: string, action: ExampleAction) => {
    setBusyExample({ id: exampleId, action });
    try {
      if (action === 'solve') {
        const runId = await quickSolve(exampleId);
        navigate(`/runs/${runId}`);
      } else {
        await loadExample(exampleId);
        navigate('/setup/data');
      }
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not load example.', 'error');
    } finally {
      setBusyExample(null);
    }
  };

  const requestExampleAction = (example: ExampleSummary, action: ExampleAction) => {
    if (draftHasContent(draft, schema)) {
      setPendingExample({ id: example.id, name: example.name, action });
      return;
    }
    void runExampleAction(example.id, action);
  };

  const startNewRun = async () => {
    setStartingNewRun(true);
    try {
      await resetDraft();
      setConfirmNewRun(false);
      navigate('/setup/data');
    } finally {
      setStartingNewRun(false);
    }
  };

  const handleNewRun = () => {
    if (draftHasContent(draft, schema)) {
      setConfirmNewRun(true);
      return;
    }
    navigate('/setup/data');
  };

  const dismissOnboarding = () => {
    setDismissed(true);
    try {
      localStorage.setItem('gallop-onboarding-dismissed', '1');
    } catch {
      /* ignore */
    }
  };

  const deviceLabel = system
    ? system.cuda_available
      ? system.devices
          .filter((device) => device.available)
          .map(
            (device) =>
              `${device.name}${device.total_memory_bytes ? ` (${formatBytes(device.total_memory_bytes)})` : ''}`,
          )
          .join(' · ')
      : 'CPU only'
    : 'Checking…';

  return (
    <div className="screen start-screen">
      <section className="hero-card">
        <div className="hero-copy">
          <span className="eyebrow">
            <Icon name="logo" size={15} /> GALLOP workbench
          </span>
          <h1>Solve a crystal structure with GALLOP</h1>
          <p>
            Prepare inputs with confidence, preview exactly what will run, watch the solve live, and
            leave with a reproducible CIF and complete provenance.
          </p>
          <div className="hero-actions">
            <Button variant="primary" size="lg" icon="play" onClick={handleNewRun}>
              New run
            </Button>
          </div>
          {workspace && (
            <div className="hero-workspace">
              <span className="mono">{workspace.name}</span>
              <span className="hero-workspace-path mono" title={workspace.path}>
                {workspace.path}
              </span>
            </div>
          )}
        </div>
        <div className="hero-motif" aria-hidden="true">
          <svg viewBox="0 0 220 180" className="motif-svg">
            <defs>
              <linearGradient id="motifA" x1="0" x2="1" y1="0" y2="1">
                <stop offset="0%" stopColor="var(--primary)" stopOpacity="0.24" />
                <stop offset="100%" stopColor="var(--accent-teal)" stopOpacity="0.12" />
              </linearGradient>
            </defs>
            <polygon points="110,14 190,58 190,124 110,168 30,124 30,58" fill="url(#motifA)" stroke="var(--border-strong)" strokeWidth="1.2" />
            <polygon points="110,40 162,69 162,115 110,144 58,115 58,69" fill="none" stroke="var(--primary)" strokeWidth="1.4" strokeDasharray="4 4" />
            <circle cx="110" cy="92" r="5" fill="var(--primary)" />
            <circle cx="80" cy="74" r="4" fill="var(--accent-teal)" />
            <circle cx="143" cy="104" r="4" fill="var(--chart-calculated)" />
            <circle cx="128" cy="63" r="3" fill="var(--text-muted)" />
            <path d="M110 92 L80 74 M110 92 L143 104 M110 92 L128 63" stroke="var(--border-strong)" strokeWidth="1.6" />
            <path d="M22 152 C56 128 86 160 118 136 S182 120 202 140" fill="none" stroke="var(--primary)" strokeWidth="1.8" opacity="0.55" />
            <path d="M22 162 C56 140 88 168 120 148 S184 134 202 152" fill="none" stroke="var(--accent-teal)" strokeWidth="1.4" opacity="0.5" strokeDasharray="3 3" />
          </svg>
        </div>
      </section>

      {!dismissed && (
        <Card
          title="First time here?"
          subtitle="Three quick steps to a first reproducible result."
          actions={
            <Button variant="ghost" size="sm" icon="x" onClick={dismissOnboarding}>
              Dismiss
            </Button>
          }
          className="onboarding-card"
        >
          <ol className="checklist">
            <li>
              <span className="checklist-num">1</span>
              <div>
                <strong>Prepare or pick inputs</strong>
                <p>Choose a packaged example or upload DASH, GSAS-II, TOPAS or SHELX files with Z-matrices.</p>
              </div>
            </li>
            <li>
              <span className="checklist-num">2</span>
              <div>
                <strong>Run an example</strong>
                <p>
                  Famotidine form B is a fast check. Use <em>Solve with defaults</em> on any example card to launch
                  without visiting Setup, or open the example in Setup to inspect its settings first.
                </p>
              </div>
            </li>
            <li>
              <span className="checklist-num">3</span>
              <div>
                <strong>Understand results</strong>
                <p>Inspect the structure, convergence, swarm distribution, profile and provenance — then download the CIF.</p>
              </div>
            </li>
          </ol>
        </Card>
      )}

      <div className="start-grid">
        <Card
          title="System readiness"
          subtitle="Live capability probe from the local GALLOP server."
          className="readiness-card"
          actions={
            <Link to="/help/diagnostics" className="text-link">
              Details & diagnostics <Icon name="arrow-right" size={14} />
            </Link>
          }
        >
          {!system ? (
            <div className="stack-sm">
              <Skeleton height={18} />
              <Skeleton height={18} width="70%" />
              <Skeleton height={18} width="50%" />
            </div>
          ) : (
            <div className="readiness-list">
              <div className="readiness-row">
                <span className={`readiness-icon ${system.cuda_available ? 'tone-success' : 'tone-neutral'}`}>
                  <Icon name={system.cuda_available ? 'gpu' : 'cpu'} size={17} />
                </span>
                <div>
                  <div className="readiness-title">
                    {system.cuda_available ? 'CUDA available' : 'CPU mode'}
                    <Badge tone={system.cuda_available ? 'success' : 'neutral'}>
                      {system.device_count} device{system.device_count === 1 ? '' : 's'}
                    </Badge>
                  </div>
                  <div className="readiness-detail">{deviceLabel}</div>
                </div>
              </div>
              <div className="readiness-row">
                <span className="readiness-icon tone-primary">
                  <Icon name="sparkle" size={17} />
                </span>
                <div>
                  <div className="readiness-title">
                    Auto backend → <span className="mono">{system.default_backend.resolved ?? 'unavailable'}</span>
                  </div>
                  <div className="readiness-detail">
                    {system.default_backend.device ?? 'unknown device'} · Torch {system.runtime.torch} · Triton{' '}
                    {system.triton.available ? system.triton.version : 'absent'}
                  </div>
                </div>
              </div>
              <div className="readiness-row">
                <span className="readiness-icon tone-neutral">
                  <Icon name="database" size={17} />
                </span>
                <div>
                  <div className="readiness-title">
                    Workspace <span className="mono">{system.default_workspace}</span>
                  </div>
                  <div className="readiness-detail mono path-line">{system.workspace_root}</div>
                </div>
              </div>
              {Object.keys(system.env_overrides).length > 0 && (
                <Banner severity="info" title="Environment overrides present">
                  {Object.keys(system.env_overrides).join(', ')} — shown in Diagnostics; explicit draft
                  settings are snapshotted for each run.
                </Banner>
              )}
              <div className="readiness-foot">
                <span className="mono">v{system.runtime.gallop}</span>
                <span className="dot-sep">·</span>
                <span>Loopback-only prototype server</span>
                <span className="dot-sep">·</span>
                <span>Compile {system.compile.available ? 'available' : 'unavailable'}</span>
              </div>
            </div>
          )}
        </Card>

        <Card
          title="Examples"
          subtitle="Repo-owned packaged datasets — no external data required."
          className="examples-card"
        >
          {examples.length === 0 ? (
            <Skeleton height={120} />
          ) : (
            <div className="example-list">
              {examples.map((example) => (
                <article key={example.id} className="example-card">
                  <div className="example-head">
                    <div>
                      <h3>{example.name}</h3>
                      <p>{example.description}</p>
                    </div>
                  </div>
                  <div className="example-meta">
                    <Badge tone="primary">{example.programme}</Badge>
                    <Badge>{example.zmatrices.length} Z-matrix{example.zmatrices.length === 1 ? '' : 'es'}</Badge>
                    <Badge>{example.total_dof ?? '—'} DoF</Badge>
                    <Badge>{example.total_atoms ?? '—'} atoms</Badge>
                    <Badge>{example.files.length} files</Badge>
                  </div>
                  <div className="example-actions">
                    <Button
                      variant="primary"
                      icon="play"
                      loading={busyExample?.id === example.id && busyExample.action === 'solve'}
                      onClick={() => requestExampleAction(example, 'solve')}
                    >
                      Solve with defaults
                    </Button>
                    <Button
                      variant="secondary"
                      icon="arrow-right"
                      loading={busyExample?.id === example.id && busyExample.action === 'use'}
                      onClick={() => requestExampleAction(example, 'use')}
                    >
                      Use in Setup
                    </Button>
                    <span className="example-files mono">
                      {example.files.map((file) => file.filename).join(' · ')}
                    </span>
                  </div>
                </article>
              ))}
            </div>
          )}
        </Card>
      </div>

      <Card
        title="Recent runs"
        subtitle={workspace ? `Latest activity in ${workspace.name}.` : undefined}
        actions={
          <Link to="/runs" className="text-link">
            View all runs <Icon name="arrow-right" size={14} />
          </Link>
        }
      >
        {runsError && <Banner severity="danger" title="Could not load recent runs">{runsError}</Banner>}
        {recentRuns === null && !runsError ? (
          <div className="stack-sm">
            <Skeleton height={44} />
            <Skeleton height={44} />
          </div>
        ) : recentRuns && recentRuns.length === 0 ? (
          <EmptyState
            icon="flask"
            title="No runs yet"
            action={
              <Button variant="primary" icon="play" onClick={() => navigate('/setup/data')}>
                Open Setup
              </Button>
            }
          >
            New runs and completed archives will appear here with status, best χ², settings and downloads.
          </EmptyState>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Structure / run</th>
                  <th>Status</th>
                  <th className="numeric">Best χ²</th>
                  <th className="numeric">Elapsed</th>
                  <th>Backend</th>
                  <th>Created</th>
                  <th className="actions-col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {(recentRuns ?? []).map((run) => (
                  <tr key={run.id}>
                    <td>
                      <div className="cell-title">{run.name}</div>
                      <div className="cell-sub mono">{run.id}</div>
                    </td>
                    <td>
                      <StatusPill status={run.status} />
                    </td>
                    <td className="numeric mono">{formatChi(run.best_chisqd)}</td>
                    <td className="numeric mono">{formatDuration(run.elapsed_seconds)}</td>
                    <td className="mono">{run.resolved_backend ?? '—'}</td>
                    <td>{formatRelative(run.created_at)}</td>
                    <td className="actions-col">
                      {isActiveStatus(run.status) ? (
                        <Link to={`/runs/${run.id}`} className="text-link">
                          Monitor
                        </Link>
                      ) : (
                        <Link to={`/results/${run.id}`} className="text-link">
                          Results
                        </Link>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Modal
        open={Boolean(pendingExample)}
        onClose={() => setPendingExample(null)}
        title="Replace the current draft?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setPendingExample(null)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              icon={pendingExample?.action === 'solve' ? 'play' : 'arrow-right'}
              onClick={() => {
                const pending = pendingExample;
                setPendingExample(null);
                if (pending) void runExampleAction(pending.id, pending.action);
              }}
            >
              {pendingExample?.action === 'solve' ? 'Load & solve' : 'Replace draft'}
            </Button>
          </>
        }
      >
        <p>
          The workspace draft already contains files, settings or restraints. Loading{' '}
          <strong>{pendingExample?.name}</strong> replaces that draft with the packaged example
          {pendingExample?.action === 'solve' ? ' and launches it with defaults.' : '.'}
        </p>
      </Modal>

      <Modal
        open={confirmNewRun}
        onClose={() => setConfirmNewRun(false)}
        title="Start a new run?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirmNewRun(false)}>
              Cancel
            </Button>
            <Button variant="primary" icon="plus" loading={startingNewRun} onClick={() => void startNewRun()}>
              Reset draft & continue
            </Button>
          </>
        }
      >
        <p>
          This resets the workspace draft to library defaults (files, settings, restraints and acknowledgements are
          cleared). Past runs keep their own snapshots.
        </p>
      </Modal>
    </div>
  );
}
