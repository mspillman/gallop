import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';
import { draftHasContent, useApp } from '../state';
import { Link, useRoute } from '../router';
import { Badge, Banner, Button, Card, EmptyState, Modal, Skeleton, StatusPill } from '../components/ui';
import { Icon } from '../components/Icon';
import { BrandHorse } from '../components/BrandMark';
import type { ExampleSummary, RunSnapshot } from '../types';
import {
  changedSettingsPaths,
  draftSummary,
  formatBytes,
  formatChi,
  formatDuration,
  formatRelative,
  isActiveStatus,
} from '../utils';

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
    validation,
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
  }, [activeRun?.id, activeRun?.status, loadRuns]);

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
      const reset = await resetDraft();
      if (!reset) return;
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

  const hasDraftContent = draftHasContent(draft, schema);
  const draftChangedCount =
    draft && schema ? changedSettingsPaths(schema, draft.settings, schema.defaults).length : 0;
  const draftBlockingCount = validation
    ? validation.issues.filter((issue) => issue.severity === 'error' || issue.requires_ack).length
    : 0;
  const draftReady = Boolean(validation?.ready && draftBlockingCount === 0);

  return (
    <div className="screen start-screen">
      <section className="hero-card">
        <div className="hero-copy">
          <span className="eyebrow">
            <BrandHorse height={24} />
            GALLOP
          </span>
          <h1>Structure solution workspace</h1>
          <p>Prepare inputs, launch runs, monitor progress and review results in one local workspace.</p>
          <div className="hero-actions">
            <Button variant="primary" size="lg" icon="play" onClick={handleNewRun}>
              New run
            </Button>
            {hasDraftContent && (
              <Button variant="secondary" size="lg" icon="sliders" onClick={() => navigate('/setup/data')}>
                Continue run draft
              </Button>
            )}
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
        <div className="hero-logo" aria-hidden="true">
          <BrandHorse height={168} />
        </div>
      </section>

      {!dismissed && (
        <Card
          title="Getting started"
          subtitle="Three steps from inputs to results."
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
                <strong>Add inputs</strong>
                <p>Start a new run or load an example below. Setup checks files, structure and settings.</p>
              </div>
            </li>
            <li>
              <span className="checklist-num">2</span>
              <div>
                <strong>Launch</strong>
                <p>
                  Use <em>Solve with defaults</em> on an example, or review the plan in Setup before launching.
                </p>
              </div>
            </li>
            <li>
              <span className="checklist-num">3</span>
              <div>
                <strong>Review</strong>
                <p>Monitor active runs in Runs. Open Results for structure, charts, provenance and downloads.</p>
              </div>
            </li>
          </ol>
        </Card>
      )}

      <Card
        title="Current run draft"
        subtitle={workspace ? `Run draft in ${workspace.name}.` : undefined}
        className="draft-card"
        actions={
          <div className="row-gap-sm">
            <Button variant="secondary" icon="sparkle" onClick={() => navigate('/presets')}>
              Setting presets
            </Button>
            {hasDraftContent && (
              <Button variant="secondary" icon="sliders" onClick={() => navigate('/setup/data')}>
                Continue in Setup
              </Button>
            )}
          </div>
        }
      >
        {!draft ? (
          <div className="stack-sm">
            <Skeleton height={22} />
            <Skeleton height={18} width="60%" />
          </div>
        ) : !hasDraftContent ? (
          <p className="muted">No files in the current run draft. Start a new run or load an example below.</p>
        ) : (
          <div className="draft-summary">
            <div className="title-row">
              <strong>Run draft: {draftSummary(draft)}</strong>
              <Badge tone="primary">{draft.programme}</Badge>
              {validation ? (
                <Badge tone={draftReady ? 'success' : 'warning'}>
                  {draftReady
                    ? 'Ready to launch'
                    : `Needs attention${draftBlockingCount > 0 ? ` · ${draftBlockingCount} blocking` : ''}`}
                </Badge>
              ) : (
                <Badge>Checking…</Badge>
              )}
            </div>
            <div className="draft-meta">
              <span>
                {draft.files.length} file{draft.files.length === 1 ? '' : 's'}
              </span>
              <span className="dot-sep">·</span>
              <span>
                {draftChangedCount} setting{draftChangedCount === 1 ? '' : 's'} changed from defaults
              </span>
              {draft.example_id && (
                <>
                  <span className="dot-sep">·</span>
                  <span>Example: {draft.example_id}</span>
                </>
              )}
              {draft.preset_id && (
                <>
                  <span className="dot-sep">·</span>
                  <span>Preset: {draft.preset_id}</span>
                </>
              )}
            </div>
          </div>
        )}
      </Card>

      <div className="start-grid">
        <Card
          title="System"
          subtitle="Detected hardware, backend defaults and workspace root."
          className="readiness-card"
          actions={
            <Link to="/help/diagnostics" className="text-link">
              Diagnostics <Icon name="arrow-right" size={14} />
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
                  {Object.keys(system.env_overrides).join(', ')} — shown in Diagnostics; explicit run draft settings are
                  snapshotted for each run.
                </Banner>
              )}
              <div className="readiness-foot">
                <span className="mono">v{system.runtime.gallop}</span>
                <span className="dot-sep">·</span>
                <span>Local server</span>
                <span className="dot-sep">·</span>
                <span>Compile {system.compile.available ? 'available' : 'unavailable'}</span>
              </div>
            </div>
          )}
        </Card>

        <Card
          title="Examples"
          subtitle="Packaged datasets included with GALLOP."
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
                    <Badge>
                      {example.zmatrices.length} Z-matrix{example.zmatrices.length === 1 ? '' : 'es'}
                    </Badge>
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
            Open Runs <Icon name="arrow-right" size={14} />
          </Link>
        }
      >
        {runsError && (
          <Banner severity="danger" title="Could not load recent runs">
            {runsError}
          </Banner>
        )}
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
                {(recentRuns ?? []).map((run) => {
                  const active = isActiveStatus(run.status);
                  const target = active ? `/runs/${run.id}` : `/results/${run.id}`;
                  return (
                    <tr key={run.id}>
                      <td>
                        <Link to={target} className="cell-title cell-title-link">
                          {run.name}
                        </Link>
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
                        <Link to={target} className="text-link">
                          {active ? 'Monitor' : 'View results'}
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Modal
        open={Boolean(pendingExample)}
        onClose={() => setPendingExample(null)}
        title="Replace the current run draft?"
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
              {pendingExample?.action === 'solve' ? 'Load & solve' : 'Replace run draft'}
            </Button>
          </>
        }
      >
        <p>
          The workspace run draft already contains files, settings or restraints. Loading{' '}
          <strong>{pendingExample?.name}</strong> replaces that run draft with the packaged example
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
              Reset run draft & continue
            </Button>
          </>
        }
      >
        <p>
          This resets the workspace run draft to defaults (files, settings, restraints and acknowledgements are cleared).
          Past runs keep their own snapshots.
        </p>
      </Modal>
    </div>
  );
}
