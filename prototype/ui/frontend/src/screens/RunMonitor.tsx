import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, ApiError, triggerDownload } from '../api';
import { useApp } from '../state';
import { useRoute, Link } from '../router';
import {
  Badge,
  Banner,
  Button,
  Card,
  EmptyState,
  Modal,
  ProgressBar,
  Skeleton,
  StatTile,
  StatusPill,
  Toggle,
} from '../components/ui';
import { Icon } from '../components/Icon';
import { LineChart, Sparkline } from '../components/Charts';
import type { RunSnapshot } from '../types';
import {
  ACTIVE_STATUSES,
  formatBytes,
  formatChi,
  formatCompact,
  formatDateTime,
  formatDuration,
  formatNumber,
  isActiveStatus,
  markerLabel,
} from '../utils';

interface LogLine {
  timestamp: string;
  level: string;
  message: string;
}

const TERMINAL = new Set(['run.completed', 'run.failed', 'run.cancelled', 'run.interrupted']);

function parseLogText(text: string): LogLine[] {
  return text
    .split('\n')
    .filter((line) => line.trim())
    .map((line) => {
      const match = line.match(/^\[(.*?)\]\s+(\w+)\s+(.*)$/);
      if (match) return { timestamp: match[1], level: match[2].toLowerCase(), message: match[3] };
      return { timestamp: '', level: 'info', message: line };
    });
}

function phaseText(status: string, phase: string): string {
  switch (phase) {
    case 'queued':
      return 'Queued — waiting for the active run slot';
    case 'preparing':
      return 'Preparing — loading structure, resolving backend';
    case 'learning_rate':
      return 'Learning-rate search in progress';
    case 'running':
      return 'Running local optimisation iterations';
    case 'finalising':
      return 'Finalising — writing manifest and archive';
    default:
      return phase || status;
  }
}

export function RunMonitorScreen({ runId }: { runId: string }) {
  const {
    workspaceId,
    setWorkspaceId,
    applyDraft,
    updateDraft,
    pushToast,
    refreshActiveRun,
  } = useApp();
  const { navigate } = useRoute();
  const [snapshot, setSnapshot] = useState<RunSnapshot | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [logLines, setLogLines] = useState<LogLine[]>([]);
  const [connection, setConnection] = useState<'connecting' | 'live' | 'reconnecting' | 'snapshot' | 'done'>('connecting');
  const [autoScroll, setAutoScroll] = useState(true);
  const [now, setNow] = useState(Date.now());
  const [cancelOpen, setCancelOpen] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [duplicating, setDuplicating] = useState(false);
  const logRef = useRef<HTMLDivElement | null>(null);
  const snapshotRef = useRef<RunSnapshot | null>(null);
  snapshotRef.current = snapshot;

  const refresh = useCallback(async () => {
    try {
      const next = await api.getRun(runId);
      setSnapshot(next);
      setLoadError(null);
      return next;
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : 'Could not load the run.');
      return null;
    }
  }, [runId]);

  useEffect(() => {
    let cancelled = false;
    let source: EventSource | null = null;
    let pollTimer: number | null = null;
    setSnapshot(null);
    setLogLines([]);
    setLoadError(null);
    setConnection('connecting');

    const startPolling = () => {
      if (pollTimer !== null) return;
      pollTimer = window.setInterval(() => {
        void refresh().then((next) => {
          if (next && !ACTIVE_STATUSES.includes(next.status)) {
            if (pollTimer !== null) window.clearInterval(pollTimer);
            pollTimer = null;
            setConnection('done');
          }
        });
      }, 1500);
    };

    const connect = () => {
      if (cancelled || typeof EventSource === 'undefined') {
        setConnection('snapshot');
        startPolling();
        return;
      }
      source = new EventSource(api.eventsUrl(runId, 0));
      source.onopen = () => {
        if (!cancelled) setConnection('live');
      };
      source.onmessage = (event) => {
        if (cancelled) return;
        let payload: any;
        try {
          payload = JSON.parse(event.data);
        } catch {
          return;
        }
        if (payload.type === 'log') {
          const data = payload.data ?? {};
          setLogLines((current) => [
            ...current,
            { timestamp: payload.timestamp ?? '', level: String(data.level ?? 'info'), message: String(data.message ?? '') },
          ]);
          return;
        }
        if (TERMINAL.has(payload.type)) {
          setConnection('done');
          window.setTimeout(async () => {
            const next = await refresh();
            if (next) setSnapshot(next);
            if (source) {
              source.close();
              source = null;
            }
            await refreshActiveRun();
          }, 180);
          return;
        }
        // Lightweight snapshot refetch on lifecycle/iteration events.
        void refresh();
      };
      source.onerror = () => {
        if (cancelled) return;
        setConnection('reconnecting');
        startPolling();
      };
    };

    (async () => {
      const first = await refresh();
      if (cancelled || !first) return;
      if (!ACTIVE_STATUSES.includes(first.status)) {
        setConnection('done');
        try {
          const text = await api.getLog(runId);
          if (!cancelled) setLogLines(parseLogText(text));
        } catch {
          /* log may not exist for some terminal states */
        }
        return;
      }
      connect();
    })();

    return () => {
      cancelled = true;
      if (source) source.close();
      if (pollTimer !== null) window.clearInterval(pollTimer);
    };
  }, [runId, refresh, refreshActiveRun]);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (autoScroll && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logLines, autoScroll]);

  const isActive = snapshot ? isActiveStatus(snapshot.status) : false;
  const elapsed = useMemo(() => {
    if (!snapshot) return 0;
    if (!snapshot.started_at || !isActive) return snapshot.elapsed_seconds;
    return Math.max(snapshot.elapsed_seconds, (now - new Date(snapshot.started_at).getTime()) / 1000);
  }, [snapshot, isActive, now]);

  const handleCancel = async () => {
    if (!snapshot) return;
    setCancelling(true);
    try {
      const next = await api.cancelRun(snapshot.id);
      setSnapshot(next);
      setCancelOpen(false);
      pushToast(
        snapshot.status === 'queued' ? 'Queued run cancelled.' : 'Cancellation requested — completed iterations are kept.',
        'info',
      );
      await refreshActiveRun();
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not cancel the run.', 'error');
    } finally {
      setCancelling(false);
    }
  };

  const handleDuplicate = async (reduced = false) => {
    if (!snapshot) return;
    setDuplicating(true);
    try {
      const result = await api.duplicateRun(snapshot.id);
      if (result.workspace_id !== workspaceId) {
        setWorkspaceId(result.workspace_id);
        pushToast(`Duplicated into workspace ${result.workspace_id}.`, 'success');
        navigate('/setup/settings');
        return;
      }
      await applyDraft(result.draft);
      if (reduced) {
        updateDraft((next) => {
          const pso = next.settings.pso ?? {};
          pso.swarm_size = Math.max(1, Math.floor(Number(pso.swarm_size ?? 1) / 2));
          const calculation = next.settings.calculation ?? {};
          calculation.reflection_percentage = Math.max(
            1,
            Math.min(50, Number(calculation.reflection_percentage ?? 100)),
          );
          next.settings.pso = pso;
          next.settings.calculation = calculation;
          next.launch.memory_opt = true;
        });
        pushToast('Duplicated with suggested reduced load — review the highlighted changes before launching.', 'info');
      } else {
        pushToast('Duplicated run into a new editable draft.', 'success');
      }
      navigate('/setup/settings');
    } catch (error) {
      pushToast(error instanceof ApiError ? error.message : 'Could not duplicate the run.', 'error');
    } finally {
      setDuplicating(false);
    }
  };

  const handleRerun = async () => {
    if (!snapshot) return;
    try {
      const response = await api.rerun(snapshot.id, false);
      pushToast('Started a new run from the stored snapshot.', 'success');
      await refreshActiveRun();
      navigate(`/runs/${response.run_id}`);
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not rerun from snapshot.', 'error');
    }
  };

  if (loadError && !snapshot) {
    return (
      <div className="screen">
        <Banner severity="danger" title="Could not open this run">
          {loadError}
        </Banner>
        <Button variant="secondary" icon="arrow-left" onClick={() => navigate('/runs')}>
          Back to runs
        </Button>
      </div>
    );
  }

  if (!snapshot) {
    return (
      <div className="screen">
        <div className="stack-md">
          <Skeleton height={34} width="45%" />
          <Skeleton height={180} />
          <div className="monitor-grid">
            <Skeleton height={280} />
            <Skeleton height={280} />
          </div>
        </div>
      </div>
    );
  }

  const summary = snapshot.settings_summary ?? {};
  const bestValues = snapshot.series
    .map((point) => point.best_so_far ?? point.best_chisqd)
    .filter((value): value is number => typeof value === 'number');
  const convergenceSeries = [
    {
      name: 'Best χ² so far',
      color: 'var(--chart-observed)',
      points: snapshot.series
        .filter((point) => typeof (point.best_so_far ?? point.best_chisqd) === 'number')
        .map((point) => ({ x: point.index + 1, y: Number(point.best_so_far ?? point.best_chisqd) })),
      area: true,
    },
    {
      name: 'Iteration best',
      color: 'var(--chart-calculated)',
      points: snapshot.series.map((point) => ({ x: point.index + 1, y: Number(point.best_chisqd) })),
      dashed: true,
    },
  ];
  const chartMarkers = snapshot.markers.flatMap((marker) =>
    marker.kinds.map((kind) => ({
      x: marker.iteration_index + 1,
      label: markerLabel(kind),
      color: 'var(--chart-marker)',
      dashed: true,
    })),
  );
  const progress = snapshot.progress_fraction;
  const indeterminate = ['preparing', 'learning_rate', 'finalising'].includes(snapshot.status);
  const artifacts = snapshot.artifacts ?? [];
  const bestArtifact = artifacts.find((item) => item.key === 'best_cif');
  const archiveArtifact = artifacts.find((item) => item.key === 'archive');
  const logArtifact = artifacts.find((item) => item.key === 'log');
  const completedIterations = snapshot.series.length;
  const failed = snapshot.status === 'failed' || snapshot.status === 'interrupted';
  const error = snapshot.error;

  return (
    <div className="screen monitor-screen">
      <div className="breadcrumb-row">
        <Link to="/runs" className="text-link">
          <Icon name="arrow-left" size={14} /> Runs
        </Link>
      </div>
      <header className="screen-head">
        <div>
          <div className="title-row">
            <h1>{snapshot.name}</h1>
            <StatusPill status={snapshot.status} />
            {snapshot.cancel_requested && isActive && <Badge tone="warning">Cancellation requested</Badge>}
          </div>
          <p className="screen-sub">
            <span className="mono">{snapshot.id}</span> · {snapshot.programme} · created {formatDateTime(snapshot.created_at)}
            {snapshot.started_at && <> · started {formatDateTime(snapshot.started_at)}</>}
          </p>
        </div>
        <div className="head-actions wrap">
          {isActive && (
            <Button variant="danger-ghost" icon="stop" onClick={() => setCancelOpen(true)}>
              Cancel run
            </Button>
          )}
          {!isActive && (
            <>
              <Button
                variant="secondary"
                icon="play"
                onClick={() => navigate(`/results/${snapshot.id}`)}
              >
                View results
              </Button>
              <Button variant="ghost" icon="copy" loading={duplicating} onClick={() => void handleDuplicate(false)}>
                Duplicate with settings
              </Button>
              <Button variant="ghost" icon="refresh" onClick={() => void handleRerun()}>
                Rerun from snapshot
              </Button>
            </>
          )}
          {archiveArtifact && (
            <Button
              variant="secondary"
              icon="download"
              onClick={() => triggerDownload(api.artifactUrl(snapshot.id, archiveArtifact.key), archiveArtifact.filename)}
            >
              Download archive
            </Button>
          )}
        </div>
      </header>

      {snapshot.warnings.length > 0 && (
        <div className="stack-sm">
          {snapshot.warnings.map((warning) => (
            <Banner key={warning} severity="warning" title="Runner warning">
              {warning}
            </Banner>
          ))}
        </div>
      )}
      {snapshot.metadata?.fallback_note && (
        <Banner severity="warning" title="Backend fallback occurred during the run">
          {snapshot.metadata.fallback_note}
        </Banner>
      )}

      {failed && error && (
        <Card
          title={error.code === 'oom' ? 'GPU ran out of memory' : snapshot.status === 'interrupted' ? 'Run interrupted' : 'Optimisation failed'}
          className="error-card"
        >
          <div className="error-panel">
            <div className="error-headline">
              <Icon name="error" size={22} />
              <div>
                <strong>{error.message}</strong>
                <span>
                  Phase: {error.phase} · {completedIterations} completed iteration(s) preserved
                </span>
              </div>
            </div>
            {error.recovery.length > 0 && (
              <ul className="recovery-list">
                {error.recovery.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            )}
            {error.code === 'oom' && (
              <div className="row-gap-sm">
                <Button variant="primary" icon="copy" loading={duplicating} onClick={() => void handleDuplicate(true)}>
                  Duplicate with reduced load
                </Button>
                <Button variant="secondary" icon="sliders" onClick={() => navigate('/setup/settings')}>
                  Edit current draft
                </Button>
              </div>
            )}
            <div className="row-gap-sm">
              <Button variant="secondary" icon="copy" loading={duplicating} onClick={() => void handleDuplicate(false)}>
                Duplicate run
              </Button>
              <Button variant="ghost" icon="refresh" onClick={() => void handleRerun()}>
                Rerun unchanged
              </Button>
            </div>
            <details className="raw-details">
              <summary>Raw error detail</summary>
              <pre>{error.raw || 'No raw detail recorded.'}</pre>
            </details>
          </div>
        </Card>
      )}

      {snapshot.status === 'completed' && (
        <Banner
          severity="success"
          title={`Run completed · best χ² ${formatChi(snapshot.best_chisqd)}`}
          action={
            <Button variant="primary" icon="chart" onClick={() => navigate(`/results/${snapshot.id}`)}>
              View results
            </Button>
          }
        >
          {completedIterations} iteration{completedIterations === 1 ? '' : 's'} completed in{' '}
          {formatDuration(snapshot.elapsed_seconds)} on {snapshot.resolved_backend ?? 'unknown backend'}.
          {bestArtifact && ' CIFs and the full archive are ready in Results.'}
        </Banner>
      )}
      {snapshot.status === 'cancelled' && (
        <Banner
          severity="info"
          title={`Run cancelled after ${completedIterations} iteration${completedIterations === 1 ? '' : 's'}`}
          action={
            completedIterations > 0 ? (
              <Button variant="secondary" icon="chart" onClick={() => navigate(`/results/${snapshot.id}`)}>
                Inspect preserved results
              </Button>
            ) : undefined
          }
        >
          Completed iterations and artifacts are preserved. Inputs and the draft are untouched.
        </Banner>
      )}

      <Card title="Progress" className="monitor-progress-card">
        {snapshot.status === 'queued' ? (
          <div className="queued-panel">
            <Icon name="queue" size={22} />
            <div>
              <strong>
                Queued{snapshot.queue_position ? ` · position ${snapshot.queue_position}` : ''}
              </strong>
              <p>The run is snapshotted and waiting for the active compute slot. Cancel is available while queued.</p>
            </div>
          </div>
        ) : (
          <>
            <div className="progress-head">
              <div>
                <strong className="progress-phase">{phaseText(snapshot.status, snapshot.phase)}</strong>
                <span className="progress-sub">
                  {snapshot.status === 'running' && (
                    <>
                      GALLOP run {Math.max(1, snapshot.run_index)} of {snapshot.total_runs} · iteration{' '}
                      {snapshot.iteration || 1} of {snapshot.total_iterations}
                    </>
                  )}
                  {snapshot.status === 'learning_rate' && 'Selected learning rate will be recorded when the search completes.'}
                  {snapshot.status === 'preparing' && 'Parsing inputs and building the structure on the server.'}
                  {snapshot.status === 'finalising' && 'Writing best CIF, manifest, log, convergence CSV and archive.'}
                  {['completed', 'failed', 'cancelled', 'interrupted'].includes(snapshot.status) &&
                    `${completedIterations} of ${snapshot.total_runs * snapshot.total_iterations} iterations completed`}
                </span>
              </div>
              <div className="progress-pct" aria-live="polite">
                {progress != null && !indeterminate ? `${Math.round(progress * 100)}%` : '—'}
              </div>
            </div>
            <ProgressBar
              value={progress}
              indeterminate={indeterminate}
              tone={snapshot.status === 'failed' ? 'danger' : snapshot.status === 'completed' ? 'success' : 'primary'}
              label="Overall run progress"
              height={10}
            />
            <div className="progress-facts">
              <div>
                <span className="fact-label">Best χ²</span>
                <strong className="tabular">{formatChi(snapshot.best_chisqd)}</strong>
              </div>
              <div>
                <span className="fact-label">Elapsed</span>
                <strong className="tabular">{formatDuration(elapsed)}</strong>
              </div>
              <div>
                <span className="fact-label">ETA</span>
                <strong className="tabular">
                  {isActive && ACTIVE_STATUSES.includes(snapshot.status) && snapshot.eta_seconds != null
                    ? `≈ ${formatDuration(snapshot.eta_seconds)}`
                    : isActive
                      ? 'estimating…'
                      : '—'}
                </strong>
              </div>
              <div>
                <span className="fact-label">Backend / device</span>
                <strong className="mono">
                  {snapshot.resolved_backend ?? 'resolving…'} · {snapshot.device ?? '—'}
                </strong>
              </div>
              <div>
                <span className="fact-label">Particles</span>
                <strong className="tabular">{formatCompact(summary.total_particles ?? null)}</strong>
              </div>
              <div>
                <span className="fact-label">Local-step progress</span>
                <strong className="mono">iteration grain</strong>
              </div>
            </div>
            <p className="field-hint">
              The current Runner reports before/after each iteration. Local-step progress and per-device multi-GPU
              progress are not streamed by this prototype; the bar reflects completed iterations only.
            </p>
          </>
        )}
      </Card>

      <div className="monitor-grid">
        <Card
          title="Convergence"
          subtitle="Best χ² so far and per-iteration best from streamed iteration events."
          actions={
            bestValues.length > 0 && (
              <span className="mini-metric">
                latest <strong className="mono">{formatChi(bestValues[bestValues.length - 1])}</strong>
              </span>
            )
          }
        >
          {snapshot.series.length === 0 ? (
            <EmptyState icon="chart" compact title="Waiting for the first completed iteration">
              {snapshot.status === 'queued'
                ? 'The convergence curve will start when this run reaches the active slot.'
                : 'Progress updates stream from the compute worker; the chart appears as soon as iteration 1 completes.'}
            </EmptyState>
          ) : (
            <>
              <div className="sparkline-row">
                <Sparkline values={bestValues} height={38} ariaLabel="Best chi-squared trend" />
              </div>
              <LineChart
                series={convergenceSeries}
                markers={chartMarkers}
                height={260}
                xLabel="Global iteration"
                yLabel="χ²"
                ariaLabel="Convergence chart of best chi-squared per iteration"
              />
            </>
          )}
        </Card>

        <Card
          title="Event timeline & artifacts"
          subtitle="Scheduled events recorded from iteration events; artifacts appear as they are produced."
        >
          {snapshot.markers.length === 0 ? (
            <p className="muted">
              No scheduled PSO events have triggered yet. Global update, torsion-shadowing removal and randomise-worst
              markers appear here when their configured iterations complete.
            </p>
          ) : (
            <ul className="timeline-list">
              {snapshot.markers.map((marker, index) => (
                <li key={`${marker.iteration_index}-${index}`}>
                  <span className="timeline-dot" />
                  <div>
                    <strong>
                      {marker.labels.length ? marker.labels.join(' · ') : marker.kinds.map(markerLabel).join(' · ')}
                    </strong>
                    <span>
                      Global iteration {marker.iteration_index + 1} · run {marker.run_index} · iteration {marker.iteration}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
          <div className="monitor-artifacts">
            <h3 className="subhead">Artifacts</h3>
            {artifacts.length === 0 ? (
              <p className="muted">Artifacts are written after the first iteration and at finalisation.</p>
            ) : (
              <ul className="artifact-list compact">
                {artifacts.map((artifact) => (
                  <li key={artifact.key}>
                    <Button
                      size="sm"
                      variant="ghost"
                      icon="download"
                      onClick={() => triggerDownload(api.artifactUrl(snapshot.id, artifact.key), artifact.filename)}
                    >
                      {artifact.label}
                    </Button>
                    <span className="mono muted">{formatBytes(artifact.size)}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>
      </div>

      <Card
        title="Live log"
        subtitle="Structured worker and supervisor events."
        actions={
          <div className="row-gap-sm">
            <Badge
              tone={
                connection === 'live'
                  ? 'success'
                  : connection === 'reconnecting' || connection === 'snapshot'
                    ? 'warning'
                    : 'neutral'
              }
              icon={connection === 'live' ? 'check' : connection === 'done' ? 'check-circle' : 'clock'}
            >
              {connection === 'live'
                ? 'SSE live'
                : connection === 'reconnecting'
                  ? 'Reconnecting — snapshot fallback active'
                  : connection === 'snapshot'
                    ? 'Snapshot polling fallback'
                    : connection === 'done'
                      ? 'Stream complete'
                      : 'Connecting…'}
            </Badge>
            <Toggle checked={autoScroll} onChange={setAutoScroll} label="Auto-scroll" />
            {logArtifact && (
              <Button
                size="sm"
                variant="ghost"
                icon="download"
                onClick={() => triggerDownload(api.artifactUrl(snapshot.id, logArtifact.key), logArtifact.filename)}
              >
                Download log
              </Button>
            )}
          </div>
        }
      >
        <div className="log-viewer" ref={logRef} tabIndex={0} aria-label="Live run log">
          {logLines.length === 0 ? (
            <p className="muted">No log lines yet.</p>
          ) : (
            logLines.map((line, index) => (
              <div key={index} className={`log-line log-${line.level}`}>
                <span className="log-time mono">{line.timestamp ? formatDateTime(line.timestamp) : ''}</span>
                <span className={`log-level log-level-${line.level}`}>{line.level.toUpperCase()}</span>
                <span className="log-message">{line.message}</span>
              </div>
            ))
          )}
        </div>
      </Card>

      <Card title="Run metadata & provenance" subtitle="Snapshotted request, settings, resolved device and inputs.">
        <div className="provenance-grid">
          <dl className="review-dl">
            <div>
              <dt>Plan</dt>
              <dd>
                {summary.n_GALLOP_runs ?? '—'} × {summary.n_GALLOP_iters ?? '—'} iterations · {summary.n_LO_iters ?? '—'} LO
                steps · {summary.optimiser ?? '—'}
              </dd>
            </div>
            <div>
              <dt>Particles / reflections</dt>
              <dd>
                {formatCompact(summary.total_particles ?? null)} particles · {summary.reflection_percentage ?? '—'}% reflections
              </dd>
            </div>
            <div>
              <dt>Seed / profile</dt>
              <dd className="mono">
                seed {snapshot.seed ?? '—'} · profile {summary.profile ? `on (step ${summary.step})` : 'off'} · restraints{' '}
                {summary.restraints_total ?? 0}
              </dd>
            </div>
            <div>
              <dt>Learning rate</dt>
              <dd className="mono">
                {snapshot.selected_lr != null
                  ? `selected ${formatNumber(snapshot.selected_lr, 5)}`
                  : summary.find_lr
                    ? 'search pending'
                    : `manual ${summary.lr ?? '—'}`}
              </dd>
            </div>
            {snapshot.metadata?.requested_backend && (
              <div>
                <dt>Backend</dt>
                <dd className="mono">
                  requested {snapshot.metadata.requested_backend} → resolved {snapshot.metadata.resolved_backend ?? '—'} ·
                  torch {snapshot.metadata.torch_version ?? '—'} · triton {snapshot.metadata.triton_version ?? '—'}
                </dd>
              </div>
            )}
          </dl>
          <div>
            <h3 className="subhead">Snapshot inputs</h3>
            <ul className="review-file-list compact">
              {(snapshot.provenance?.input_files ?? []).map((file) => (
                <li key={`${file.snapshot_name}-${file.sha256}`}>
                  <div>
                    <span className="mono">{file.original_name}</span>
                    <Badge tone="neutral">{file.role}</Badge>
                  </div>
                  <div className="review-file-meta">
                    <span className="mono" title={file.sha256}>
                      {String(file.sha256 ?? '').slice(0, 12)}…
                    </span>
                    <span>{formatBytes(file.size ?? null)}</span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </Card>

      <Modal
        open={cancelOpen}
        onClose={() => setCancelOpen(false)}
        title="Cancel run?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setCancelOpen(false)}>
              Keep running
            </Button>
            <Button variant="danger" icon="stop" loading={cancelling} onClick={() => void handleCancel()}>
              Cancel run
            </Button>
          </>
        }
      >
        <p>
          Completed iterations and their CIFs will be kept and remain downloadable. The current iteration may be lost,
          and the GPU/CPU worker is stopped cleanly. Inputs and the draft are untouched.
        </p>
      </Modal>
    </div>
  );
}
